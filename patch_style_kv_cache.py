"""Project-local joint text/style KV caching for Klein 4B.

Text and style attend to each other, never to generated/content tokens. The
generated/content branch reads all tokens. `isolated` recomputes this graph;
`cached` reuses its text/style KV banks, one per timestep, for fixed weights
and one (prompt, style) pair at a time. Clear banks after changing weights/LoRA.
The existing style-kv CLI/API names are retained; DiffSynth source is untouched.
"""
from __future__ import annotations

import hashlib
from types import MethodType

import torch

from diffsynth.core.attention import attention_forward
from diffsynth.diffusion.base_pipeline import PipelineUnit
from diffsynth.models.flux2_dit import (
    Flux2Attention, Flux2ParallelSelfAttention, _get_qkv_projections, apply_rotary_emb,
)
from diffsynth.pipelines.flux2_image import Flux2Unit_EditImageEmbedder


def _attention(module, q, k, v, rope, style_tokens, text_tokens, capture):
    if rope is not None:
        q = apply_rotary_emb(q, rope, sequence_dim=1)
        k = apply_rotary_emb(k, rope, sequence_dim=1)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if (text_tokens is None or text_tokens < 0 or style_tokens <= 0
            or text_tokens + style_tokens > q.shape[1]):
        raise ValueError("Invalid text prefix/style suffix for joint condition attention")
    style_start = q.shape[1] - style_tokens

    # Full sequence: [text, generated, content, style]. The closed condition
    # group is [text, style], retaining both directions of their interaction.
    def condition(tensor):
        return torch.cat([tensor[:, :text_tokens], tensor[:, style_start:]], dim=1)

    condition_k, condition_v = condition(k), condition(v)
    if capture is not None:
        if torch.is_grad_enabled():
            raise ValueError("Persistent KV extraction is inference-only")
        capture[module._style_kv_key] = (
            condition_k.detach().clone(), condition_v.detach().clone(),
        )

    def attend(query, key, value):
        return attention_forward(query, key, value, q_pattern="b s n d",
                                 k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")

    # Two rectangular attentions implement the mask without materializing NxN.
    condition_output = attend(condition(q), condition_k, condition_v)
    if style_start > text_tokens:
        active_output = attend(q[:, text_tokens:style_start], k, v)
        output = torch.cat([condition_output[:, :text_tokens], active_output,
                            condition_output[:, text_tokens:]], dim=1)
    else:
        # Prefill contains only text+style, in the same order as this output.
        output = condition_output
    return output.flatten(2, 3)


def _double_forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None,
                    image_rotary_emb=None, kv_cache=None, style_tokens=0, text_tokens=None,
                    style_kv_capture=None, **kwargs):
    if not style_tokens:
        return self._style_kv_original_forward(
            hidden_states, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask,
            image_rotary_emb=image_rotary_emb, kv_cache=kv_cache, **kwargs)
    if attention_mask is not None or kv_cache is not None:
        raise ValueError("Joint condition isolation cannot be combined with an external attention mask/KV bank")
    if text_tokens != (encoder_hidden_states.shape[1] if encoder_hidden_states is not None else 0):
        raise ValueError("Text token count must match the double-stream text input")
    q, k, v, tq, tk, tv = _get_qkv_projections(self, hidden_states, encoder_hidden_states)
    q = self.norm_q(q.unflatten(-1, (self.heads, -1)))
    k = self.norm_k(k.unflatten(-1, (self.heads, -1)))
    v = v.unflatten(-1, (self.heads, -1))
    if encoder_hidden_states is not None:
        tq = self.norm_added_q(tq.unflatten(-1, (self.heads, -1)))
        tk = self.norm_added_k(tk.unflatten(-1, (self.heads, -1)))
        tv = tv.unflatten(-1, (self.heads, -1))
        q, k, v = torch.cat([tq, q], 1), torch.cat([tk, k], 1), torch.cat([tv, v], 1)
    output = _attention(self, q, k, v, image_rotary_emb, style_tokens, text_tokens, style_kv_capture)
    if encoder_hidden_states is not None:
        text, output = output.split([encoder_hidden_states.shape[1], hidden_states.shape[1]], dim=1)
        text = self.to_add_out(text)
    output = self.to_out[1](self.to_out[0](output))
    return (output, text) if encoder_hidden_states is not None else output


def _single_forward(self, hidden_states, attention_mask=None, image_rotary_emb=None,
                    kv_cache=None, style_tokens=0, text_tokens=None, style_kv_capture=None, **kwargs):
    if not style_tokens:
        return self._style_kv_original_forward(
            hidden_states, attention_mask=attention_mask, image_rotary_emb=image_rotary_emb,
            kv_cache=kv_cache, **kwargs)
    if attention_mask is not None or kv_cache is not None:
        raise ValueError("Joint condition isolation cannot be combined with an external attention mask/KV bank")
    qkv, mlp = self.to_qkv_mlp_proj(hidden_states).split(
        [3 * self.inner_dim, self.mlp_hidden_dim * self.mlp_mult_factor], dim=-1)
    q, k, v = qkv.chunk(3, dim=-1)
    q = self.norm_q(q.unflatten(-1, (self.heads, -1)))
    k = self.norm_k(k.unflatten(-1, (self.heads, -1)))
    v = v.unflatten(-1, (self.heads, -1))
    output = _attention(self, q, k, v, image_rotary_emb, style_tokens, text_tokens, style_kv_capture)
    return self.to_out(torch.cat([output, self.mlp_act_fn(mlp)], dim=-1))


def _tensor_digest(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        cpu = tensor.detach().cpu().contiguous()
        digest.update(str((tuple(cpu.shape), cpu.dtype)).encode())
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class JointConditionLayoutUnit(PipelineUnit):
    def __init__(self, controller):
        text_params = {"prompt_embeds": "prompt_embeds", "text_ids": "text_ids"}
        super().__init__(seperate_cfg=True,
                         input_params=("edit_latents", "edit_image_ids", "cfg_scale"),
                         input_params_posi=text_params, input_params_nega=text_params,
                         output_params=("style_tokens", "condition_cache_key", "token_merge_state"))
        self.controller = controller

    def process(self, pipe, edit_latents, edit_image_ids, cfg_scale, prompt_embeds, text_ids):
        if cfg_scale != 1:
            raise ValueError("Style KV modes currently require CFG 1")
        if edit_latents is None or edit_image_ids is None or edit_latents.shape[0] != 1:
            raise ValueError("Style KV modes require a single [content, style] pair")
        if (prompt_embeds is None or text_ids is None or prompt_embeds.shape[0] != 1
                or text_ids.shape[:2] != prompt_embeds.shape[:2]):
            raise ValueError("Joint KV modes require matching text embeddings and position IDs")
        roles = edit_image_ids[0, :, 0].detach().cpu()
        content = int((roles == 10).sum())
        style = int((roles == 20).sum())
        if (not content or not style or content + style != edit_latents.shape[1]
                or not torch.all(roles[:content] == 10) or not torch.all(roles[content:] == 20)):
            raise ValueError("Expected exactly two references in [content, style] order")
        key = (_tensor_digest(prompt_embeds, text_ids, edit_latents[:, -style:], edit_image_ids[:, -style:])
               if self.controller.mode == "cached" else None)
        outputs = {"style_tokens": style, "condition_cache_key": key}
        merge = getattr(pipe.dit, "token_merge", None)
        if getattr(merge, "uses_datme", False) or getattr(merge, "per_layer", False):
            # One request, even on a KV hit. Never store content/output routes in the style bank.
            outputs["token_merge_state"] = {}
        return outputs


class StyleKVCache:
    def __init__(self, mode):
        self.mode = mode
        self.hits = self.misses = 0
        self.clear()

    def clear(self):
        """Discard cached values after a prompt/style, weights, or LoRA change."""
        self.condition_key = None
        self.banks = {}

    def stats(self):
        return {"mode": self.mode, "scope": "text_style", "hits": self.hits, "misses": self.misses,
                "timestep_banks": len(self.banks),
                "bytes": sum(t.numel() * t.element_size() for bank in self.banks.values()
                             for pair in bank.values() for t in pair)}

    def model_fn(self, dit, latents=None, timestep=None, embedded_guidance=None,
                 prompt_embeds=None, text_ids=None, image_ids=None, edit_latents=None,
                 edit_image_ids=None, style_tokens=0, condition_cache_key=None, kv_cache=None,
                 extra_text_embedding=None, use_gradient_checkpointing=False,
                 use_gradient_checkpointing_offload=False, **kwargs):
        if not style_tokens or edit_latents is None:
            raise ValueError("Missing style layout; use the attached pipeline with [content, style]")
        if kv_cache is not None or extra_text_embedding is not None:
            raise ValueError("External KV caches/extra text embeddings are unsupported in style KV modes")
        generated_tokens = latents.shape[1]
        guidance = torch.tensor([embedded_guidance], device=latents.device)
        model_timestep = timestep / 1000
        bank = None
        joint_kwargs = {"style_tokens": style_tokens, "text_tokens": prompt_embeds.shape[1]}
        if self.mode == "cached":
            if torch.is_grad_enabled():
                raise ValueError("Use isolated mode for training; persistent cached tensors cannot track weight updates")
            if condition_cache_key is None:
                raise ValueError("Missing joint text/style cache identity")
            if condition_cache_key != self.condition_key:
                self.clear()
                self.condition_key = condition_cache_key
            key = (tuple(model_timestep.detach().cpu().flatten().tolist()), float(embedded_guidance),
                   str(latents.device), str(latents.dtype))
            bank = self.banks.get(key)
            if bank is None:
                bank = {}
                # Joint [text, style] prefill is independent of content/noise.
                # Both retain their original timestep modulation and stream weights.
                prefill_kwargs = {**joint_kwargs, "style_kv_capture": bank}
                merge = getattr(dit, "token_merge", None)
                if getattr(merge, "attn_destination", None) == "cycle":
                    # Reuse the scalar already read for the bank key without sharing dynamic routes.
                    prefill_kwargs["token_merge_state"] = {"model_timestep": key[0][0]}
                dit(hidden_states=edit_latents[:, -style_tokens:],
                    encoder_hidden_states=prompt_embeds, timestep=model_timestep,
                    img_ids=edit_image_ids[:, -style_tokens:], txt_ids=text_ids, guidance=guidance,
                    joint_attention_kwargs=prefill_kwargs)
                self.banks[key] = bank
                self.misses += 1
            else:
                self.hits += 1
            edit_latents = edit_latents[:, :-style_tokens]
            edit_image_ids = edit_image_ids[:, :-style_tokens]
            # All text K/V are in the bank. Run only generated+content tokens;
            # native DiT attention appends the cached [text, style] keys/values.
            prompt_embeds, text_ids = prompt_embeds[:, :0], text_ids[:, :0]
            joint_kwargs = None
        # Forward the same per-image state to each dynamic call, never to prefill.
        if kwargs.get("token_merge_state") is not None:
            if self.mode == "cached":
                # The cache lookup already read this scalar from the device.
                kwargs["token_merge_state"]["model_timestep"] = key[0][0]
            joint_kwargs = {**(joint_kwargs or {}), "token_merge_state": kwargs["token_merge_state"]}
        prediction = dit(
            hidden_states=torch.cat([latents, edit_latents], dim=1),
            encoder_hidden_states=prompt_embeds, timestep=model_timestep, guidance=guidance,
            img_ids=torch.cat([image_ids, edit_image_ids], dim=1), txt_ids=text_ids,
            joint_attention_kwargs=joint_kwargs, kv_cache=bank,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )
        return prediction[:, :generated_tokens]


def attach_style_kv_cache(pipe, mode="isolated"):
    """Patch only this instance; preserve parameter names and the original mode."""
    if mode == "off":
        return None
    if mode not in ("isolated", "cached") or hasattr(pipe, "style_kv_cache"):
        raise ValueError("Invalid mode or style KV adapter already attached")
    if pipe.dit is None or pipe.dit.context_embedder.in_features != 7680:
        raise ValueError("Style KV modes currently support Klein 4B only")
    for kind, blocks, expected, forward in (
        ("double", pipe.dit.transformer_blocks, Flux2Attention, _double_forward),
        ("single", pipe.dit.single_transformer_blocks, Flux2ParallelSelfAttention, _single_forward),
    ):
        for i, block in enumerate(blocks):
            if not isinstance(block.attn, expected):
                raise ValueError("Unsupported DiT attention module")
    index = next(i for i, unit in enumerate(pipe.units) if isinstance(unit, Flux2Unit_EditImageEmbedder))
    controller = StyleKVCache(mode)
    for kind, blocks, forward in (("double", pipe.dit.transformer_blocks, _double_forward),
                                  ("single", pipe.dit.single_transformer_blocks, _single_forward)):
        for i, block in enumerate(blocks):
            attention = block.attn
            attention._style_kv_key = f"{kind}_{i}"
            attention._style_kv_original_forward = attention.forward
            attention.forward = MethodType(forward, attention)
    pipe.units.insert(index + 1, JointConditionLayoutUnit(controller))
    pipe.model_fn = controller.model_fn
    pipe.style_kv_cache = controller
    # The layer-skip patch may receive just pipe.dit. Invalidate the same banks
    # when its execution mask changes; keys always use original layer indices.
    pipe.dit._style_kv_cache_controller = controller
    return controller
