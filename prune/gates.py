"""Instance-local whole-block gates and trainable, checkpoint-initialized LoRA."""
from __future__ import annotations

from contextlib import contextmanager
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


class LayerGates(nn.Module):
    def __init__(self, dit, layers, initial_keep_probability=0.95):
        super().__init__()
        device = next(dit.parameters()).device
        logit = math.log(initial_keep_probability / (1 - initial_keep_probability))
        self.logits = nn.Parameter(torch.full((len(layers),), logit, device=device, dtype=torch.float32))
        self.enabled = False
        self.ablate = None
        self.temperature = 1.0
        self.hard = True
        self.noise = torch.zeros_like(self.logits)
        self.original_forwards = []
        for index, row in enumerate(layers):
            block = dit.get_submodule(row["name"])
            original = block.forward
            self.original_forwards.append((block, original))
            block.forward = MethodType(self._forward(original, index, row["name"].startswith("transformer_blocks.")), block)

    def _forward(self, original, index, double):
        gates = self

        def forward(block, hidden_states, encoder_hidden_states=None, **kwargs):
            if not gates.enabled and gates.ablate != index:
                return original(hidden_states, encoder_hidden_states, **kwargs)
            if double:
                identity = (encoder_hidden_states, hidden_states)
            else:
                joined = (torch.cat([encoder_hidden_states, hidden_states], dim=1)
                          if encoder_hidden_states is not None else hidden_states)
                if kwargs.get("split_hidden_states", False):
                    ntext = (encoder_hidden_states.shape[1] if encoder_hidden_states is not None
                             else kwargs["text_seq_len"])
                    identity = (joined[:, :ntext], joined[:, ntext:])
                else:
                    identity = joined
            if gates.ablate == index:
                return identity
            # Evaluate the residual even for a hard zero: its gate needs an STE gradient.
            output = original(hidden_states, encoder_hidden_states, **kwargs)
            weight = gates.value(index)

            def blend(x, y):
                w = weight.to(x.dtype)
                # Hard 0/1 gives bitwise identity/original output even in BF16;
                # x + w*(y-x) can introduce an extra subtract/add rounding.
                return (1 - w) * x + w * y

            if isinstance(identity, tuple):
                return tuple(blend(x, y) for x, y in zip(identity, output))
            return blend(identity, output)

        return forward

    def probabilities(self):
        return self.logits.sigmoid()

    def sample(self, temperature, hard=True):
        self.temperature, self.hard = temperature, hard
        u = torch.rand_like(self.logits).clamp_(1e-6, 1 - 1e-6)
        # Keep this noise unchanged until every backward/checkpoint recomputation finishes.
        self.noise = u.log() - torch.log1p(-u)

    def value(self, index):
        soft = ((self.logits[index] + self.noise[index]) / self.temperature).sigmoid()
        return (soft >= 0.5).to(soft.dtype) - soft.detach() + soft if self.hard else soft

    def expected_ratio(self, layer_parameters, shared_parameters, total_parameters):
        return (shared_parameters + (self.probabilities() * layer_parameters).sum()) / total_parameters

    def remove(self):
        for block, forward in self.original_forwards:
            block.forward = forward
        self.original_forwards.clear()


class CenteredLoRA(nn.Module):
    """Frozen fused teacher + alpha * (B A - B_initial A_initial).

    Centering makes the student exactly equal to current fused inference at
    initialization, including the backbone's BF16 fusion rounding. Only A/B
    train; the original factors and fused backbone remain fixed.
    """
    def __init__(self, a, b, alpha, device):
        super().__init__()
        self.a = nn.Parameter(a.to(device=device, dtype=torch.float32).clone())
        self.b = nn.Parameter(b.to(device=device, dtype=torch.float32).clone())
        self.register_buffer("initial_a", self.a.detach().clone())
        self.register_buffer("initial_b", self.b.detach().clone())
        self.alpha = alpha

    def forward(self, x):
        x = x.float()
        return self.alpha * (F.linear(F.linear(x, self.a), self.b)
                             - F.linear(F.linear(x, self.initial_a), self.initial_b))


class TrainableLoRA:
    def __init__(self, dit, state, alpha):
        self.enabled = False
        self.adapters = {}
        self.original_forwards = []
        for key in sorted(state):
            if not key.endswith(".lora_A.weight"):
                continue
            name = key.removesuffix(".lora_A.weight")
            linear = dit.get_submodule(name)
            adapter = CenteredLoRA(state[key], state[name + ".lora_B.weight"], alpha, linear.weight.device)
            linear.add_module("_prune_lora", adapter)
            original = linear.forward
            self.original_forwards.append((linear, original))
            self.adapters[name] = adapter
            linear.forward = MethodType(self._forward(original), linear)

    def _forward(self, original):
        controller = self

        def forward(linear, x):
            result = original(x)
            if controller.enabled:
                result = result + linear._prune_lora(x).to(result.dtype)
            return result

        return forward

    def parameters(self):
        return [p for adapter in self.adapters.values() for p in adapter.parameters()]

    def state_dict(self):
        return {name + suffix: tensor.detach().cpu().contiguous()
                for name, adapter in self.adapters.items()
                for suffix, tensor in ((".lora_A.weight", adapter.a), (".lora_B.weight", adapter.b))}

    def remove(self):
        for linear, forward in self.original_forwards:
            linear.forward = forward
            delattr(linear, "_prune_lora")
        self.original_forwards.clear()


@contextmanager
def student_mode(pipe, gates, lora):
    """Keep this context open through backward, including checkpoint recomputation."""
    previous = (pipe.style_kv_cache.mode, gates.enabled, lora.enabled)
    pipe.style_kv_cache.mode, gates.enabled, lora.enabled = "isolated", True, True
    try:
        yield
    finally:
        pipe.style_kv_cache.mode, gates.enabled, lora.enabled = previous
    # Teacher-only banks remain valid: fused base/initial teacher factors never change.
