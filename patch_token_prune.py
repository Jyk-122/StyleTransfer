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
TOKEN_GROUPS = ("content_output", "text_style")


def validate_token_prune_options(keep_ratio, budget_weight=1.0, temperature=1.0,
                                 initial_keep_probability=0.95, *,
                                 content_output_keep_ratio=None, text_style_keep_ratio=None,
                                 content_output_budget_weight=None, text_style_budget_weight=None):
    grouped = content_output_keep_ratio is not None or text_style_keep_ratio is not None
    if grouped:
        if content_output_keep_ratio is None or text_style_keep_ratio is None:
            raise ValueError("Provide both content_output_keep_ratio and text_style_keep_ratio for grouped budgets")
        if keep_ratio is not None:
            raise ValueError("Choose the global keep_ratio OR both group keep ratios; do not combine them")
    elif content_output_budget_weight is not None or text_style_budget_weight is not None:
        raise ValueError("Group budget weights require both group keep ratios")
    ratios = (("content_output_keep_ratio", content_output_keep_ratio), ("text_style_keep_ratio", text_style_keep_ratio)) \
        if grouped else (("keep_ratio", 1.0 if keep_ratio is None else keep_ratio),)
    weights = (("budget_weight", budget_weight),) + tuple(
        (name, value) for name, value in (("content_output_budget_weight", content_output_budget_weight),
                                         ("text_style_budget_weight", text_style_budget_weight)) if value is not None)
    for name, value in (*ratios, *weights, ("temperature", temperature),
                        ("initial_keep_probability", initial_keep_probability)):
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"Token pruning {name} must be a finite number")
    if any(not 0 < value <= 1 for _, value in ratios) or any(value < 0 for _, value in weights) or temperature <= 0:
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


def _group_gate_sums(gates, text_tokens, style_tokens):
    """Sum BEFORE gather in original [text, output, content, style] order."""
    style_start = gates.shape[1] - style_tokens
    return torch.stack([gates[:, text_tokens:style_start].sum(),
                        gates[:, :text_tokens].sum() + gates[:, style_start:].sum()])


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
    group_sums, group_argmax_sums = [], []
    group_sizes = (hidden_states.shape[1] - ns, nt + ns)
    layer_counts = {}
    group_layer_counts = {group: {} for group in TOKEN_GROUPS}

    def record(key, gates, selected, selected_text, selected_style):
        group_sums.append(_group_gate_sums(gates, nt, ns))
        group_argmax_sums.append(_group_gate_sums(self.token_prune_routers[key].last_argmax_gates, nt, ns))
        condition_selected = selected_text + selected_style
        layer_counts[key] = (selected, gates.numel())
        group_layer_counts["content_output"][key] = (selected - condition_selected, group_sizes[0])
        group_layer_counts["text_style"][key] = (condition_selected, group_sizes[1])

    for i, block in enumerate(self.transformer_blocks):
        key = f"double_{i}"
        # Sample ONCE, outside gradient checkpointing. Recomputing the block
        # backward reuses this exact gate and layout; other forwards cannot alter it.
        gates = self.token_prune_routers[key](torch.cat([encoder_hidden_states, hidden_states], 1))
        ti = gates[0, :nt].detach().nonzero().flatten()
        ii = gates[0, nt:].detach().nonzero().flatten()
        indices = torch.cat([ti, ii + nt])
        # Styles form the image suffix; reuse these counts for attention layout.
        selected_style = (ii >= hidden_states.shape[1] - ns).sum().item() if ns and ii.numel() else 0
        record(key, gates, indices.numel(), ti.numel(), selected_style)
        if not indices.numel():
            _empty_capture(block, hidden_states, capture, key)
            continue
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
        selected_text = (indices < nt).sum().item() if nt and indices.numel() else 0
        selected_style = (indices >= hidden_states.shape[1] - ns).sum().item() if ns and indices.numel() else 0
        record(key, gates, indices.numel(), selected_text, selected_style)
        if not indices.numel():
            _empty_capture(block, hidden_states, capture, key)
            continue
        output = gradient_checkpoint_forward(
            _run_single, use_gradient_checkpointing, use_gradient_checkpointing_offload,
            block=block, hidden_states=hidden_states.index_select(1, indices),
            gates=gates.index_select(1, indices), layout=(selected_text, selected_style), capture=capture,
            temb_mod_params=mod_single, image_rotary_emb=tuple(r.index_select(0, indices) for r in rope),
            kv_cache=None if kv_cache is None else kv_cache[key],
        )
        hidden_states = hidden_states.index_copy(1, indices, output)

    controller.group_gate_sums = torch.stack(group_sums).sum(0)
    controller.group_token_counts = tuple(size * len(layer_counts) for size in group_sizes)
    controller.group_argmax_gate_sums = torch.stack(group_argmax_sums).sum(0)
    controller.gate_sum = controller.group_gate_sums.sum()
    controller.token_count = sum(controller.group_token_counts)
    controller.argmax_gate_sum = controller.group_argmax_gate_sums.sum()
    controller.last_layer_counts = layer_counts
    controller.last_group_layer_counts = group_layer_counts
    controller.last_scope = "content_output" if kv_cache is not None else "text_style" if capture is not None else "all"
    if capture is not None:
        # Store statistics separately: StyleKVCache banks remain strictly K/V pairs.
        controller.condition_token_count = nt + ns
    if kv_cache is not None:
        controller.last_layer_counts = {
            key: (kept + kv_cache[key][0].shape[1], count + controller.condition_token_count)
            for key, (kept, count) in layer_counts.items()}
        # Current gates cover only content/output. Read selected condition counts
        # from THIS timestep's bank, not from the most recently prefetched timestep.
        controller.last_group_layer_counts["text_style"] = {
            key: (kv_cache[key][0].shape[1], controller.condition_token_count) for key in layer_counts}
    output = self.proj_out(self.norm_out(hidden_states[:, nt:], temb))
    return output


class TokenPrune:
    def __init__(self, dit, keep_ratio, budget_weight, temperature, initial_keep_probability, *,
                 content_output_keep_ratio=None, text_style_keep_ratio=None,
                 content_output_budget_weight=None, text_style_budget_weight=None):
        self.dit = dit
        self.budget_mode = "grouped" if content_output_keep_ratio is not None else "global"
        if self.budget_mode == "global" and keep_ratio is None:
            keep_ratio = 1.0  # Preserve the Python API's original default.
        self.keep_ratio, self.budget_weight = keep_ratio, budget_weight
        self.temperature, self.initial_keep_probability = temperature, initial_keep_probability
        self.group_targets = dict(zip(TOKEN_GROUPS, (content_output_keep_ratio, text_style_keep_ratio)))
        self.group_budget_weights = dict(zip(TOKEN_GROUPS, (
            budget_weight if content_output_budget_weight is None else content_output_budget_weight,
            budget_weight if text_style_budget_weight is None else text_style_budget_weight)))
        self.gate_sum = None
        self.argmax_gate_sum = None
        self.token_count = 0
        self.group_gate_sums = self.group_argmax_gate_sums = None
        self.group_token_counts = (0, 0)
        self.group_ratios, self.group_argmax_ratios, self.group_losses = {}, {}, {}
        self.weighted_budget_loss = None
        self.last_layer_counts = {}
        self.last_group_layer_counts = {group: {} for group in TOKEN_GROUPS}
        self.condition_token_count = 0
        self.last_scope = None

    def budget_loss(self):
        """Return (unweighted penalty, overall ratio); expose weighted_budget_loss.

        Each group has its own original-token denominator. Grouped mode replaces
        the global penalty with two separate penalties, with no compensation
        between groups. DDP reduces sums/counts BEFORE division/squaring. Gradient
        accumulation averages microbatch losses as usual; it does not accumulate
        a differentiable graph across optimizer steps.
        """
        if self.gate_sum is None:
            raise RuntimeError("Run an isolated forward before requesting token budget loss")
        if self.last_scope != "all":
            raise RuntimeError("Token budget loss requires isolated training with all four token types")
        if any(count <= 0 for count in self.group_token_counts):
            raise ValueError("Training budgets require nonempty content/output and text/style groups")
        totals = self.group_gate_sums
        counts = totals.new_tensor(self.group_token_counts)
        deterministic = self.group_argmax_gate_sums.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            from torch.distributed.nn.functional import all_reduce
            totals = all_reduce(totals)
            torch.distributed.all_reduce(counts)
            torch.distributed.all_reduce(deterministic)
        self.group_ratios = dict(zip(TOKEN_GROUPS, (totals / counts).unbind()))
        self.group_argmax_ratios = dict(zip(TOKEN_GROUPS, (deterministic / counts).unbind()))
        ratio = totals.sum() / counts.sum()
        self.argmax_keep_ratio = deterministic.sum() / counts.sum()
        if self.budget_mode == "grouped":
            self.group_losses = {group: (self.group_ratios[group] - self.group_targets[group]).square()
                                 for group in TOKEN_GROUPS}
            penalty = sum(self.group_losses.values())
            self.weighted_budget_loss = sum(self.group_budget_weights[group] * self.group_losses[group]
                                            for group in TOKEN_GROUPS)
        else:
            penalty = (ratio - self.keep_ratio).square()
            self.weighted_budget_loss = self.budget_weight * penalty
        return penalty, ratio

    def group_metrics(self):
        """Detached training scalars; call after budget_loss()."""
        metrics = {}
        for group in TOKEN_GROUPS:
            prefix = f"token_prune/{group}/"
            ratio = self.group_ratios[group].detach()
            metrics.update({prefix + "keep_ratio": ratio, prefix + "prune_ratio": 1 - ratio,
                            prefix + "argmax_keep_ratio": self.group_argmax_ratios[group].detach()})
            if self.budget_mode == "grouped":
                metrics.update({prefix + "target_keep_ratio": self.group_targets[group],
                                prefix + "budget_loss": self.group_losses[group].detach(),
                                prefix + "weighted_budget_loss":
                                    self.group_budget_weights[group] * self.group_losses[group].detach()})
        return metrics

    def config(self):
        return {"mode": "token_prune", "scope": "text_style_content_output", "keep_ratio": self.keep_ratio,
                "budget_mode": self.budget_mode, "group_targets": self.group_targets,
                "group_budget_weights": self.group_budget_weights if self.budget_mode == "grouped" else None,
                "budget_weight": self.budget_weight, "temperature": self.temperature,
                "initial_keep_probability": self.initial_keep_probability,
                "router_parameters": sum(p.numel() for p in self.dit.token_prune_routers.parameters()),
                "checkpoint_prefix": ROUTER_PREFIX, "inference_routing": "argmax",
                "budget_definition": "token-weighted hard-ST gates over original tokens/layers/ranks; group-specific denominators; not FLOPs"}

    def stats(self):
        def summarize(layers):
            kept, count = sum(k for k, _ in layers.values()), sum(n for _, n in layers.values())
            ratio = kept / count if count else None
            return {"kept": kept, "total": count, "keep_ratio": ratio,
                    "prune_ratio": 1 - ratio if ratio is not None else None,
                    "layers": {key: {"kept": k, "total": n} for key, (k, n) in layers.items()}}
        return {**summarize(self.last_layer_counts),
                "scope": "last_dit_forward_all_tokens_including_cached_condition",
                "groups": {group: summarize(self.last_group_layer_counts[group]) for group in TOKEN_GROUPS}}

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


def attach_token_prune(model, keep_ratio=None, budget_weight=1.0, temperature=1.0,
                       initial_keep_probability=0.95, checkpoint=None, trainable=False, *,
                       content_output_keep_ratio=None, text_style_keep_ratio=None,
                       content_output_budget_weight=None, text_style_budget_weight=None):
    """Attach after the existing LoRA and attach_style_kv_cache; patch instances only.

    Training initializes from an ordinary LoRA or resumes routers from the same
    combined file. Inference requires a combined checkpoint. Keep ratio controls
    training loss, not a top-k quota; inference uses learned deterministic gates.
    """
    group_options = dict(content_output_keep_ratio=content_output_keep_ratio, text_style_keep_ratio=text_style_keep_ratio,
                         content_output_budget_weight=content_output_budget_weight, text_style_budget_weight=text_style_budget_weight)
    validate_token_prune_options(keep_ratio, budget_weight, temperature, initial_keep_probability, **group_options)
    dit = model.dit if hasattr(model, "dit") else model
    if any(hasattr(dit, name) for name in ("token_prune", "layer_prune", "token_merge", "structured_prune")):
        raise ValueError("Attach token pruning only once, separately from layer/structured pruning or token merging")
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
    controller = TokenPrune(dit, keep_ratio, budget_weight, temperature, initial_keep_probability, **group_options)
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
