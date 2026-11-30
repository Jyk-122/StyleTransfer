"""Instance-local token routing for the text_style_kvcache Klein pipeline.

Gather before each complete block; scatter the gated block output back into the
original sequence. Skipped tokens retain their state and can return next layer.
The base model and its layer/position indices are unchanged. Router tensors live
under dit.token_prune_routers and are saved alongside the ONE trainable LoRA.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from diffsynth.core.attention import attention_forward
from diffsynth.core.gradient import gradient_checkpoint_forward
from diffsynth.models.flux2_dit import (
    Flux2Attention, Flux2ParallelSelfAttention, _get_qkv_projections, apply_rotary_emb,
)


ROUTER_PREFIX = "token_prune_routers."


def validate_token_prune_options(keep_ratio, budget_weight=1.0, temperature=1.0,
                                 initial_keep_probability=0.95):
    for name, value in (("keep_ratio", keep_ratio), ("budget_weight", budget_weight),
                        ("temperature", temperature), ("initial_keep_probability", initial_keep_probability)):
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"Token pruning {name} must be a finite number")
    if not 0 < keep_ratio <= 1 or budget_weight < 0 or temperature <= 0:
        raise ValueError("Token pruning requires 0 < keep_ratio <= 1, budget_weight >= 0, temperature > 0")
    if not 0 < initial_keep_probability < 1:
        raise ValueError("Token pruning initial_keep_probability must be between 0 and 1 (exclusive)")


def read_token_prune_state(checkpoint, required=True):
    """Read routers only, accepting normal stripped or training-module prefixes.

    LoRA loaders already ignore these non-LoRA keys. No second LoRA is created.
    An ordinary pretrained LoRA is a valid initialization when required=False.
    """
    def router_key(name):
        for prefix in ("", "dit.", "pipe.dit.", "module.pipe.dit."):
            if name.startswith(prefix + ROUTER_PREFIX):
                return name[len(prefix + ROUTER_PREFIX):]
        return None

    state = {}
    if checkpoint is not None:
        if isinstance(checkpoint, Mapping):
            pairs = ((key, value) for key, value in checkpoint.items() if router_key(key) is not None)
            state = {router_key(key): value for key, value in pairs}
        else:
            from safetensors import safe_open
            with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    name = router_key(key)
                    if name is not None:
                        if name in state:
                            raise ValueError(f"Duplicate router checkpoint key: {name}")
                        state[name] = handle.get_tensor(key)
    if required and not state:
        raise ValueError("Checkpoint has no token_prune_routers; use the LoRA+router checkpoint from token-pruned training")
    for name, value in state.items():
        if not torch.is_tensor(value) or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"Invalid router tensor: {name}")
    return state


class _RouterLinear(nn.Linear):
    def forward(self, features):
        # Use a module call so existing CPU-offload hooks can move its parameters.
        return F.linear(features.float(), self.weight.float(), self.bias.float())


class TokenRouter(nn.Module):
    """One small tokenwise linear classifier per layer; no cross-token features."""
    def __init__(self, dim, initial_keep_probability, temperature):
        super().__init__()
        self.proj = _RouterLinear(dim, 2)
        self.temperature = temperature
        nn.init.zeros_(self.proj.weight)
        with torch.no_grad():
            self.proj.bias.copy_(torch.tensor([0.0, math.log(initial_keep_probability / (1 - initial_keep_probability))]))

    def forward(self, hidden_states):
        # Keep logits and the ST/budget calculation in FP32, including under AMP.
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            features = F.layer_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=1e-6)
            logits = self.proj(features)
            self.last_argmax_gates = (logits.detach().argmax(dim=-1) == 1).float()
            if self.training and torch.is_grad_enabled():
                return F.gumbel_softmax(logits, tau=self.temperature, hard=True, dim=-1)[..., 1]
            return self.last_argmax_gates


def _attend(q, k, v):
    if q.shape[1] == 0:
        return q.to(v.dtype)
    return attention_forward(q, k, v, q_pattern="b s n d", k_pattern="b s n d",
                             v_pattern="b s n d", out_pattern="b s n d")


def _packed_attention(module, q, k, v, rope, layout, gates, bank, capture):
    if rope is not None:
        q = apply_rotary_emb(q, rope, sequence_dim=1)
        k = apply_rotary_emb(k, rope, sequence_dim=1)
    q, k = q.to(v.dtype), k.to(v.dtype)
    nt, ns = layout
    end = q.shape[1] - ns
    if bank is not None:
        # Runtime contains only selected generated/content tokens. Bank K/V have
        # already been selected by the SAME condition gate during prefill.
        k, v = torch.cat([k, bank[0]], 1), torch.cat([v, bank[1]], 1)
        return _attend(q, k, v).flatten(2, 3)

    def condition(tensor):
        return torch.cat([tensor[:, :nt], tensor[:, end:]], dim=1)

    ck, cv = condition(k), condition(v)
    # All selected gates are 1 in the forward pass. This ST V gate exposes the
    # condition router to the task loss via K/V, including the final layer whose
    # text/style block outputs are otherwise unused by the image prediction.
    cg = condition(gates.unsqueeze(-1)).squeeze(-1)
    cv = cv * cg[:, :, None, None].to(cv.dtype)
    if capture is not None:
        capture[module._style_kv_key] = (ck.detach().clone(), cv.detach().clone())
    co = _attend(condition(q), ck, cv)
    # Keep original [text, generated, content, style] ordering in isolated mode.
    all_v = torch.cat([cv[:, :nt], v[:, nt:end], cv[:, nt:]], 1)
    active = _attend(q[:, nt:end], k, all_v)
    return torch.cat([co[:, :nt], active, co[:, nt:]], 1).flatten(2, 3)


def _double_attention(self, hidden_states, encoder_hidden_states=None, image_rotary_emb=None,
                      kv_cache=None, token_prune_layout=None, token_prune_gates=None,
                      style_kv_capture=None, **kwargs):
    if token_prune_layout is None:
        return self._token_prune_original_forward(hidden_states, encoder_hidden_states=encoder_hidden_states,
            image_rotary_emb=image_rotary_emb, kv_cache=kv_cache, style_kv_capture=style_kv_capture, **kwargs)
    q, k, v, tq, tk, tv = _get_qkv_projections(self, hidden_states, encoder_hidden_states)
    q = self.norm_q(q.unflatten(-1, (self.heads, -1)))
    k = self.norm_k(k.unflatten(-1, (self.heads, -1)))
    v = v.unflatten(-1, (self.heads, -1))
    tq = self.norm_added_q(tq.unflatten(-1, (self.heads, -1)))
    tk = self.norm_added_k(tk.unflatten(-1, (self.heads, -1)))
    tv = tv.unflatten(-1, (self.heads, -1))
    q, k, v = torch.cat([tq, q], 1), torch.cat([tk, k], 1), torch.cat([tv, v], 1)
    output = _packed_attention(self, q, k, v, image_rotary_emb, token_prune_layout,
                               token_prune_gates, kv_cache, style_kv_capture)
    text, output = output.split([encoder_hidden_states.shape[1], hidden_states.shape[1]], dim=1)
    return self.to_out[1](self.to_out[0](output)), self.to_add_out(text)


def _single_attention(self, hidden_states, image_rotary_emb=None, kv_cache=None,
                      token_prune_layout=None, token_prune_gates=None, style_kv_capture=None, **kwargs):
    if token_prune_layout is None:
        return self._token_prune_original_forward(hidden_states, image_rotary_emb=image_rotary_emb,
                                                  kv_cache=kv_cache, style_kv_capture=style_kv_capture, **kwargs)
    qkv, mlp = self.to_qkv_mlp_proj(hidden_states).split(
        [3 * self.inner_dim, self.mlp_hidden_dim * self.mlp_mult_factor], dim=-1)
    q, k, v = qkv.chunk(3, dim=-1)
    q = self.norm_q(q.unflatten(-1, (self.heads, -1)))
    k = self.norm_k(k.unflatten(-1, (self.heads, -1)))
    v = v.unflatten(-1, (self.heads, -1))
    output = _packed_attention(self, q, k, v, image_rotary_emb, token_prune_layout,
                               token_prune_gates, kv_cache, style_kv_capture)
    return self.to_out(torch.cat([output, self.mlp_act_fn(mlp)], dim=-1))


def _run_double(block, hidden_states, encoder_hidden_states, gates, layout, capture, **kwargs):
    text, image = block(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                        joint_attention_kwargs={"token_prune_layout": layout, "token_prune_gates": gates,
                                                "style_kv_capture": capture}, **kwargs)
    nt = encoder_hidden_states.shape[1]
    return text * gates[:, :nt, None].to(text.dtype), image * gates[:, nt:, None].to(image.dtype)


def _run_single(block, hidden_states, gates, layout, capture, **kwargs):
    output = block(hidden_states=hidden_states, encoder_hidden_states=None,
                   joint_attention_kwargs={"token_prune_layout": layout, "token_prune_gates": gates,
                                           "style_kv_capture": capture}, **kwargs)
    return output * gates[..., None].to(output.dtype)


def _empty_capture(block, hidden, capture, key):
    if capture is not None:
        shape = (1, 0, block.attn.heads, block.attn.inner_dim // block.attn.heads)
        capture[key] = (hidden.new_empty(shape), hidden.new_empty(shape))


def _forward(self, hidden_states, encoder_hidden_states=None, timestep=None,
             img_ids=None, txt_ids=None, guidance=None, joint_attention_kwargs=None,
             kv_cache=None, use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
    controller = self.token_prune
    joint = dict(joint_attention_kwargs or {})
    joint.pop("scale", None)  # Native Klein forward also does not apply this value.
    ns = joint.pop("style_tokens", 0)
    nt = encoder_hidden_states.shape[1]
    if joint.pop("text_tokens", nt) != nt or hidden_states.shape[0] != 1 or encoder_hidden_states.shape[0] != 1:
        raise ValueError("Token pruning requires matching text layout and batch size 1 per process")
    capture = joint.pop("style_kv_capture", None)
    if joint or ns < 0 or ns > hidden_states.shape[1]:
        raise ValueError("Unsupported token-pruning attention arguments/layout")
    if kv_cache is None and ns == 0:
        raise ValueError("Token pruning requires text_style_kvcache isolation or a prefilled KV bank")
    if kv_cache is not None and (nt or ns or capture is not None):
        raise ValueError("Cached runtime must contain only generated/content tokens")
    if (capture is not None or kv_cache is not None) and torch.is_grad_enabled():
        raise ValueError("Persistent token-pruned K/V are inference-only; train with isolated mode")

    timestep = timestep.to(hidden_states.dtype) * 1000
    guidance = guidance.to(hidden_states.dtype) * 1000 if guidance is not None else None
    temb = self.time_guidance_embed(timestep, guidance)
    mod_img = self.double_stream_modulation_img(temb)
    mod_txt = self.double_stream_modulation_txt(temb)
    mod_single = self.single_stream_modulation(temb)[0]
    hidden_states = self.x_embedder(hidden_states)
    encoder_hidden_states = self.context_embedder(encoder_hidden_states)
    ir = self.pos_embed(img_ids[0] if img_ids.ndim == 3 else img_ids)
    tr = self.pos_embed(txt_ids[0] if txt_ids.ndim == 3 else txt_ids)
    rope = tuple(torch.cat([t, i], 0) for t, i in zip(tr, ir))
    gate_sums, counts = [], []
    layer_counts = {}

    for i, block in enumerate(self.transformer_blocks):
        key = f"double_{i}"
        # Sample ONCE, outside gradient checkpointing. Recomputing the block
        # backward reuses this exact gate and layout; other forwards cannot alter it.
        gates = self.token_prune_routers[key](torch.cat([encoder_hidden_states, hidden_states], 1))
        ti = gates[0, :nt].detach().nonzero().flatten()
        ii = gates[0, nt:].detach().nonzero().flatten()
        indices = torch.cat([ti, ii + nt])
        gate_sums.append(gates.sum())
        counts.append(gates.numel())
        layer_counts[key] = (indices.numel(), gates.numel())
        if not indices.numel():
            _empty_capture(block, hidden_states, capture, key)
            continue
        # Styles form the image suffix. Count from indices without a second draw.
        selected_style = (ii >= hidden_states.shape[1] - ns).sum().item() if ns else 0
        text, image = gradient_checkpoint_forward(
            _run_double, use_gradient_checkpointing, use_gradient_checkpointing_offload,
            block=block, hidden_states=hidden_states.index_select(1, ii),
            encoder_hidden_states=encoder_hidden_states.index_select(1, ti),
            gates=gates.index_select(1, indices), layout=(ti.numel(), selected_style), capture=capture,
            temb_mod_params_img=mod_img, temb_mod_params_txt=mod_txt,
            image_rotary_emb=tuple(r.index_select(0, indices) for r in rope),
            kv_cache=None if kv_cache is None else kv_cache[key],
        )
        encoder_hidden_states = encoder_hidden_states.index_copy(1, ti, text)
        hidden_states = hidden_states.index_copy(1, ii, image)

    hidden_states = torch.cat([encoder_hidden_states, hidden_states], 1)
    for i, block in enumerate(self.single_transformer_blocks):
        key = f"single_{i}"
        gates = self.token_prune_routers[key](hidden_states)
        indices = gates[0].detach().nonzero().flatten()
        gate_sums.append(gates.sum())
        counts.append(gates.numel())
        layer_counts[key] = (indices.numel(), gates.numel())
        if not indices.numel():
            _empty_capture(block, hidden_states, capture, key)
            continue
        selected_text = (indices < nt).sum().item() if nt else 0
        selected_style = (indices >= hidden_states.shape[1] - ns).sum().item() if ns else 0
        output = gradient_checkpoint_forward(
            _run_single, use_gradient_checkpointing, use_gradient_checkpointing_offload,
            block=block, hidden_states=hidden_states.index_select(1, indices),
            gates=gates.index_select(1, indices), layout=(selected_text, selected_style), capture=capture,
            temb_mod_params=mod_single, image_rotary_emb=tuple(r.index_select(0, indices) for r in rope),
            kv_cache=None if kv_cache is None else kv_cache[key],
        )
        hidden_states = hidden_states.index_copy(1, indices, output)

    controller.gate_sum = torch.stack(gate_sums).sum()
    controller.token_count = sum(counts)
    controller.argmax_gate_sum = torch.stack([r.last_argmax_gates.sum() for r in self.token_prune_routers.values()]).sum()
    controller.last_layer_counts = layer_counts
    controller.last_scope = "content_output" if kv_cache is not None else "text_style" if capture is not None else "all"
    if capture is not None:
        # Store statistics separately: StyleKVCache banks remain strictly K/V pairs.
        controller.condition_token_count = nt + ns
    if kv_cache is not None:
        controller.last_layer_counts = {
            key: (kept + kv_cache[key][0].shape[1], count + controller.condition_token_count)
            for key, (kept, count) in layer_counts.items()}
    output = self.proj_out(self.norm_out(hidden_states[:, nt:], temb))
    return output


class TokenPrune:
    def __init__(self, dit, keep_ratio, budget_weight, temperature, initial_keep_probability):
        self.dit = dit
        self.keep_ratio, self.budget_weight = keep_ratio, budget_weight
        self.temperature, self.initial_keep_probability = temperature, initial_keep_probability
        self.gate_sum = None
        self.argmax_gate_sum = None
        self.token_count = 0
        self.last_layer_counts = {}
        self.condition_token_count = 0
        self.last_scope = None

    def budget_loss(self):
        """Global token-weighted hard-ST keep ratio, including dropped tokens.

        DDP reduces sums/counts across ranks before applying the square. Gradient
        accumulation averages microbatch losses as usual; it does not accumulate
        a differentiable graph across optimizer steps.
        """
        if self.gate_sum is None:
            raise RuntimeError("Run an isolated forward before requesting token budget loss")
        if self.last_scope != "all":
            raise RuntimeError("Token budget loss requires isolated training with all four token types")
        total = self.gate_sum
        count = total.new_tensor(self.token_count)
        deterministic = self.argmax_gate_sum.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            from torch.distributed.nn.functional import all_reduce
            total = all_reduce(total)
            torch.distributed.all_reduce(count)
            torch.distributed.all_reduce(deterministic)
        ratio = total / count
        self.argmax_keep_ratio = deterministic / count
        return (ratio - self.keep_ratio).square(), ratio

    def config(self):
        return {"mode": "token_prune", "scope": "text_style_content_output", "keep_ratio": self.keep_ratio,
                "budget_weight": self.budget_weight, "temperature": self.temperature,
                "initial_keep_probability": self.initial_keep_probability,
                "router_parameters": sum(p.numel() for p in self.dit.token_prune_routers.parameters()),
                "checkpoint_prefix": ROUTER_PREFIX, "inference_routing": "argmax",
                "budget_definition": "mean hard-ST gate over all original tokens and layers; not FLOPs"}

    def stats(self):
        layers = dict(self.last_layer_counts)
        count = sum(n for _, n in layers.values())
        return {"keep_ratio": sum(k for k, _ in layers.values()) / count if count else None,
                "scope": "last_dit_forward_all_tokens_including_cached_condition", "layers": {
                    key: {"kept": k, "total": n} for key, (k, n) in layers.items()}}

    def load_routers(self, checkpoint, required=True):
        state = read_token_prune_state(checkpoint, required=required)
        if state:
            expected = self.dit.token_prune_routers.state_dict()
            if state.keys() != expected.keys() or any(state[k].shape != expected[k].shape for k in state):
                raise ValueError("Router checkpoint layers/shapes do not match this DiT")
            self.dit.token_prune_routers.load_state_dict(state, strict=True)
        self.dit._style_kv_cache_controller.clear()
        self.condition_token_count = 0
        return bool(state)


def attach_token_prune(model, keep_ratio=1.0, budget_weight=1.0, temperature=1.0,
                       initial_keep_probability=0.95, checkpoint=None, trainable=False):
    """Attach after the existing LoRA and attach_style_kv_cache; patch instances only.

    Training initializes from an ordinary LoRA or resumes routers from the same
    combined file. Inference requires a combined checkpoint. Keep ratio controls
    training loss, not a top-k quota; inference uses learned deterministic gates.
    """
    validate_token_prune_options(keep_ratio, budget_weight, temperature, initial_keep_probability)
    dit = model.dit if hasattr(model, "dit") else model
    if hasattr(dit, "token_prune") or hasattr(dit, "layer_prune"):
        raise ValueError("Attach token pruning only once; combining layer and token pruning is not supported")
    cache = getattr(dit, "_style_kv_cache_controller", None)
    if cache is None or (trainable and cache.mode != "isolated"):
        raise ValueError("Attach text_style_kvcache first; training requires isolated mode")
    if trainable and not any(".lora_A." in n and p.requires_grad for n, p in dit.named_parameters()):
        raise ValueError("Initialize the one trainable DiT LoRA before attaching token pruning")
    groups = (("double", dit.transformer_blocks, Flux2Attention, _double_attention),
              ("single", dit.single_transformer_blocks, Flux2ParallelSelfAttention, _single_attention))
    routers = nn.ModuleDict()
    for kind, blocks, expected, _ in groups:
        for i, block in enumerate(blocks):
            if not isinstance(block.attn, expected):
                raise ValueError("Token pruning supports Klein double/single attention only")
            routers[f"{kind}_{i}"] = TokenRouter(block.attn.inner_dim, initial_keep_probability, temperature)
    if not routers:
        raise ValueError("Token pruning requires at least one DiT block")
    controller = TokenPrune(dit, keep_ratio, budget_weight, temperature, initial_keep_probability)
    # Validate the checkpoint before modifying any forwards or requires_grad flags.
    state = read_token_prune_state(checkpoint, required=not trainable)
    if state:
        expected = routers.state_dict()
        if state.keys() != expected.keys() or any(state[k].shape != expected[k].shape for k in state):
            raise ValueError("Router checkpoint layers/shapes do not match this DiT")
        routers.load_state_dict(state, strict=True)
    for name, parameter in dit.named_parameters():
        parameter.requires_grad_(trainable and parameter.requires_grad and (".lora_A." in name or ".lora_B." in name))
    dit.token_prune_routers = routers.to(device=next(dit.parameters()).device, dtype=torch.float32)
    routers.requires_grad_(trainable).train(trainable)
    for _, blocks, _, forward in groups:
        for block in blocks:
            block.attn._token_prune_original_forward = block.attn.forward
            block.attn.forward = MethodType(forward, block.attn)
    dit._token_prune_original_forward = dit.forward
    dit.forward = MethodType(_forward, dit)
    dit.token_prune = controller
    if model is not dit:
        model.token_prune = controller
    cache.clear()
    return controller
