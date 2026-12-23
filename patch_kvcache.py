"""Fixed-timestep condition KV for Klein-4B, local to a single pipeline.

Full sequence [text, output, content, style]. Text and style form a closed
group. Content reads that group and itself. Only output reads all tokens.
Training recomputes the same graph with gradients, including during OPD.
"""
from __future__ import annotations

from types import MethodType

import torch

from diffsynth.core.attention import attention_forward
from diffsynth.core.gradient import gradient_checkpoint_forward
from diffsynth.models.flux2_dit import (
    Flux2Attention, Flux2ParallelSelfAttention, _get_qkv_projections, apply_rotary_emb,
)
from diffsynth.pipelines.flux2_image import Flux2Unit_EditImageEmbedder
from patch_style_kv_cache import JointConditionLayoutUnit


def _attend(q, k, v):
    return attention_forward(q, k, v, q_pattern="b s n d", k_pattern="b s n d",
                             v_pattern="b s n d", out_pattern="b s n d").flatten(2, 3)


def _attention(layer, q, k, v, rope, kv_cache, *, output_tokens=0, text_tokens=0, style_tokens=0,
               style_kv_capture=None, content_kv_capture=None, content_kv=None):
    if rope is not None:
        q = apply_rotary_emb(q, rope, sequence_dim=1)
        k = apply_rotary_emb(k, rope, sequence_dim=1)
    q, k = q.to(v.dtype), k.to(v.dtype)

    # Cache post-normalization, post-RoPE keys. Copy slices so a small cache
    # never keeps the full fused QKV+MLP projection or output tokens alive.
    if style_kv_capture is not None:
        style_kv_capture[layer] = (k.clone(), v.clone())
        return _attend(q, k, v)
    if content_kv is not None:
        # Later steps project only output. Append both banks in one copy.
        ck, cv = content_kv[layer]
        return _attend(q, torch.cat((k, ck, kv_cache[0]), 1),
                       torch.cat((v, cv, kv_cache[1]), 1))
    if content_kv_capture is not None:
        # Step 0 projects [output, content] together, with text/style cached.
        content_kv_capture[layer] = (k[:, output_tokens:].clone(), v[:, output_tokens:].clone())
        k, v = torch.cat((k, kv_cache[0]), 1), torch.cat((v, kv_cache[1]), 1)
        return torch.cat((_attend(q[:, :output_tokens], k, v),
                          _attend(q[:, output_tokens:], k[:, output_tokens:], v[:, output_tokens:])), 1)

    # Training. Reorder [T,O,C,S] to [O,C,T,S] after RoPE so each query
    # group reads a contiguous suffix, in the same KV order as inference.
    content_end = q.shape[1] - style_tokens

    def reorder(x):
        return torch.cat((x[:, text_tokens:content_end], x[:, :text_tokens], x[:, content_end:]), 1)

    q, k, v = reorder(q), reorder(k), reorder(v)
    ts = content_end - text_tokens
    output = _attend(q[:, :output_tokens], k, v)
    content = _attend(q[:, output_tokens:ts], k[:, output_tokens:], v[:, output_tokens:])
    condition = _attend(q[:, ts:], k[:, ts:], v[:, ts:])
    return torch.cat((condition[:, :text_tokens], output, content, condition[:, text_tokens:]), 1)


def _double_forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None,
                    image_rotary_emb=None, kv_cache=None, **layout):
    if not layout:
        return self._kv_original_forward(hidden_states, encoder_hidden_states, attention_mask,
                                         image_rotary_emb, kv_cache)
    if attention_mask is not None:
        raise ValueError("External attention masks are incompatible with --kv-mode on")
    q, k, v, tq, tk, tv = _get_qkv_projections(self, hidden_states, encoder_hidden_states)
    q = self.norm_q(q.unflatten(-1, (self.heads, -1)))
    k = self.norm_k(k.unflatten(-1, (self.heads, -1)))
    v = v.unflatten(-1, (self.heads, -1))
    n_text = encoder_hidden_states.shape[1]
    if n_text:
        tq = self.norm_added_q(tq.unflatten(-1, (self.heads, -1)))
        tk = self.norm_added_k(tk.unflatten(-1, (self.heads, -1)))
        tv = tv.unflatten(-1, (self.heads, -1))
        q, k, v = torch.cat((tq, q), 1), torch.cat((tk, k), 1), torch.cat((tv, v), 1)
    result = _attention(self._kv_key, q, k, v, image_rotary_emb, kv_cache, **layout)
    return self.to_out[1](self.to_out[0](result[:, n_text:])), self.to_add_out(result[:, :n_text])


def _single_forward(self, hidden_states, attention_mask=None, image_rotary_emb=None, kv_cache=None, **layout):
    if not layout:
        return self._kv_original_forward(hidden_states, attention_mask, image_rotary_emb, kv_cache)
    if attention_mask is not None:
        raise ValueError("External attention masks are incompatible with --kv-mode on")
    qkv, mlp = self.to_qkv_mlp_proj(hidden_states).split(
        [3 * self.inner_dim, self.mlp_hidden_dim * self.mlp_mult_factor], dim=-1)
    q, k, v = qkv.chunk(3, dim=-1)
    q = self.norm_q(q.unflatten(-1, (self.heads, -1)))
    k = self.norm_k(k.unflatten(-1, (self.heads, -1)))
    v = v.unflatten(-1, (self.heads, -1))
    result = _attention(self._kv_key, q, k, v, image_rotary_emb, kv_cache, **layout)
    return self.to_out(torch.cat((result, self.mlp_act_fn(mlp)), -1))


def _mixed_modulation(params, text, output, references):
    """Expand two modulation rows [current t, zero] in [T,O,C,S] order."""
    def expand(x):
        return torch.cat((x[1:].expand(-1, text, -1), x[:1].expand(-1, output, -1),
                          x[1:].expand(-1, references, -1)), dim=1)
    return tuple(tuple(expand(x) for x in group) for group in params)


def _dit_forward(self, hidden_states, encoder_hidden_states=None, timestep=None, img_ids=None,
                 txt_ids=None, guidance=None, joint_attention_kwargs=None, kv_cache=None,
                 use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
    # Text/style prefill (all zero) and output-only steps (all current t)
    # already have uniform modulation and can use the original DiT forward.
    output = (joint_attention_kwargs or {}).get("output_tokens")
    if output is None:
        return self._kv_original_forward(
            hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids, guidance,
            joint_attention_kwargs, kv_cache, use_gradient_checkpointing, use_gradient_checkpointing_offload)

    text = encoder_hidden_states.shape[1]
    references = hidden_states.shape[1] - output
    t = timestep.to(hidden_states.dtype).reshape(1) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = self.time_guidance_embed(torch.cat((t, torch.zeros_like(t))), guidance)
    img_mod = _mixed_modulation(self.double_stream_modulation_img(temb), 0, output, references)
    txt_mod = self.double_stream_modulation_txt(temb[1:])
    single_mod = _mixed_modulation(self.single_stream_modulation(temb), text, output, references)[0]
    image = self.x_embedder(hidden_states)
    context = self.context_embedder(encoder_hidden_states)
    ids = torch.cat((txt_ids[0] if txt_ids.ndim == 3 else txt_ids,
                     img_ids[0] if img_ids.ndim == 3 else img_ids), 0)
    common = dict(use_gradient_checkpointing=use_gradient_checkpointing,
                  use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                  image_rotary_emb=self.pos_embed(ids), joint_attention_kwargs=joint_attention_kwargs)
    for i, block in enumerate(self.transformer_blocks):
        context, image = gradient_checkpoint_forward(
            block, hidden_states=image, encoder_hidden_states=context,
            temb_mod_params_img=img_mod, temb_mod_params_txt=txt_mod,
            kv_cache=None if kv_cache is None else kv_cache[f"double_{i}"], **common)
    hidden = torch.cat((context, image), dim=1)
    for i, block in enumerate(self.single_transformer_blocks):
        hidden = gradient_checkpoint_forward(
            block, hidden_states=hidden, encoder_hidden_states=None, temb_mod_params=single_mod,
            kv_cache=None if kv_cache is None else kv_cache[f"single_{i}"], **common)
    return self.proj_out(self.norm_out(hidden[:, text:text + output], temb[:1]))


class _LayoutUnit(JointConditionLayoutUnit):
    """Validate [content, style] and allocate a fresh content bank per pipeline call."""
    def __init__(self, controller):
        super().__init__(controller)
        self.input_params += ("positive_only_lora",)
        self.output_params += ("content_bank",)

    def process(self, pipe, positive_only_lora=None, **kwargs):
        layout = super().process(pipe, **kwargs)
        if self.controller.mode == "cached":
            layout["content_bank"] = {}
            if positive_only_lora is not None:
                # A per-call adapter can change even with identical inputs.
                # Reuse the bank within this generation only.
                layout["condition_cache_key"] = object()
        return layout


def _bank_bytes(bank):
    return sum(t.numel() * t.element_size() for pair in bank.values() for t in pair)


class KVCache:
    def __init__(self, training):
        # The layout unit only hashes prompt/style tensors for cached inference.
        self.mode = "isolated" if training else "cached"
        self.hits = self.misses = self.content_builds = self.content_hits = 0
        self.clear()

    def clear(self):
        """Call after changing the DiT weights or LoRA in an existing pipeline."""
        self.condition_key = None
        self.condition_bank = {}
        self.last_content_bytes = 0

    def stats(self):
        return dict(mode="on", scope="text_style_content", hits=self.hits, misses=self.misses,
                    timestep_banks=int(bool(self.condition_bank)), bytes=_bank_bytes(self.condition_bank),
                    content_builds=self.content_builds, content_hits=self.content_hits,
                    last_content_bytes=self.last_content_bytes)

    def model_fn(self, dit, latents=None, timestep=None, embedded_guidance=None,
                 prompt_embeds=None, text_ids=None, image_ids=None, edit_latents=None,
                 edit_image_ids=None, style_tokens=0, condition_cache_key=None, content_bank=None,
                 kv_cache=None, extra_text_embedding=None, use_gradient_checkpointing=False,
                 use_gradient_checkpointing_offload=False, **kwargs):
        if not style_tokens or edit_latents is None or latents.shape[0] != 1:
            raise ValueError("--kv-mode on requires one [content, style] pair")
        if kv_cache is not None or extra_text_embedding is not None:
            raise ValueError("External KV caches/extra text embeddings are unsupported with --kv-mode on")
        guidance = torch.tensor([embedded_guidance], device=latents.device)
        t = timestep / 1000
        output = latents.shape[1]
        if self.mode == "isolated":
            # No persistent tensors even during no_grad student rollouts.
            return dit(
                hidden_states=torch.cat((latents, edit_latents), 1), encoder_hidden_states=prompt_embeds,
                img_ids=torch.cat((image_ids, edit_image_ids), 1), txt_ids=text_ids, timestep=t, guidance=guidance,
                joint_attention_kwargs=dict(output_tokens=output, text_tokens=prompt_embeds.shape[1],
                                            style_tokens=style_tokens),
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload)

        if torch.is_grad_enabled():
            raise ValueError("Attach with training=True to recompute conditions with gradients")
        if condition_cache_key is None or content_bank is None:
            raise ValueError("Missing KV layout from the pipeline")
        key = (condition_cache_key, float(embedded_guidance), latents.device, latents.dtype)
        if key != self.condition_key:
            self.clear()
            bank = {}
            dit(hidden_states=edit_latents[:, -style_tokens:], encoder_hidden_states=prompt_embeds,
                img_ids=edit_image_ids[:, -style_tokens:], txt_ids=text_ids, timestep=torch.zeros_like(t),
                guidance=guidance, joint_attention_kwargs={"style_kv_capture": bank})
            self.condition_key, self.condition_bank = key, bank
            self.misses += 1
        else:
            self.hits += 1

        common = dict(encoder_hidden_states=prompt_embeds[:, :0], txt_ids=text_ids[:, :0],
                      timestep=t, guidance=guidance, kv_cache=self.condition_bank)
        if not content_bank:
            result = dit(hidden_states=torch.cat((latents, edit_latents[:, :-style_tokens]), 1),
                         img_ids=torch.cat((image_ids, edit_image_ids[:, :-style_tokens]), 1),
                         joint_attention_kwargs=dict(output_tokens=output, content_kv_capture=content_bank),
                         **common)
            self.content_builds += 1
            self.last_content_bytes = _bank_bytes(content_bank)
            return result
        self.content_hits += 1
        return dit(hidden_states=latents, img_ids=image_ids,
                   joint_attention_kwargs={"content_kv": content_bank}, **common)


def attach_kvcache(pipe, mode="on", *, training=False):
    """Attach once after LoRA loading. The original text_style_kvcache stays separate."""
    if mode == "off":
        return None
    if mode != "on" or hasattr(pipe, "kv_cache") or hasattr(pipe, "style_kv_cache"):
        raise ValueError("Invalid --kv-mode or a KV adapter is already attached")
    dit = pipe.dit
    if dit is None or dit.context_embedder.in_features != 7680:
        raise ValueError("--kv-mode on currently supports Klein 4B only")
    groups = (("double", dit.transformer_blocks, Flux2Attention, _double_forward),
              ("single", dit.single_transformer_blocks, Flux2ParallelSelfAttention, _single_forward))
    for _, blocks, expected, _ in groups:
        if any(not isinstance(block.attn, expected) or hasattr(block, "_layer_prune_skip") for block in blocks):
            raise ValueError("--kv-mode on requires unpruned Klein attention blocks")
    index = next(i for i, unit in enumerate(pipe.units) if isinstance(unit, Flux2Unit_EditImageEmbedder))
    controller = KVCache(training)
    for kind, blocks, _, forward in groups:
        for i, block in enumerate(blocks):
            attn = block.attn
            attn._kv_key = f"{kind}_{i}"
            attn._kv_original_forward = attn.forward
            attn.forward = MethodType(forward, attn)
    dit._kv_original_forward = dit.forward
    dit.forward = MethodType(_dit_forward, dit)
    pipe.units.insert(index + 1, _LayoutUnit(controller))
    pipe.model_fn = controller.model_fn
    pipe.kv_cache = controller
    return controller
