"""Small, language-free DiT derived from ManiFlow's DiTX implementation.

Self-attention and the MLP use adaLN-Zero. Observation cross-attention is a
plain residual branch, matching the retained OFP configuration's DiT choice.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalPosEmb(nn.Module):
    """ManiFlow's continuous-time sinusoidal embedding."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        half = self.dim // 2
        frequency = torch.exp(torch.arange(half, device=time.device) * (-math.log(10000) / (half - 1)))
        phase = time[:, None] * frequency[None, :]
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


class CrossAttention(nn.Module):
    def __init__(self, dim, heads, qkv_bias=True, qk_norm=True):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.query = nn.Linear(dim, dim, bias=qkv_bias)
        self.key_value = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.query_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.key_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.output = nn.Linear(dim, dim)

    def forward(self, x, context):
        b, length, dim = x.shape
        query = self.query(x).reshape(b, length, self.heads, self.head_dim).transpose(1, 2)
        kv = self.key_value(context).reshape(b, -1, 2, self.heads, self.head_dim)
        key, value = kv.permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(self.query_norm(query), self.key_norm(key), value)
        return self.output(result.transpose(1, 2).reshape(b, length, dim))


class DiTBlock(nn.Module):
    def __init__(self, dim, heads, attention_dropout=0.0, qkv_bias=True, qk_norm=True):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(dim, heads, dropout=attention_dropout, batch_first=True)
        self.cross_attention = CrossAttention(dim, heads, qkv_bias, qk_norm)
        self.norm_self = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm_cross = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, time, context):
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(time).unsqueeze(1).chunk(6, -1)
        query = self.norm_self(x) * (1 + scale_a) + shift_a
        x = x + gate_a * self.self_attention(query, query, query, need_weights=False)[0]
        x = x + self.cross_attention(self.norm_cross(x), context)
        return x + gate_m * self.mlp(self.norm_mlp(x) * (1 + scale_m) + shift_m)


class IntervalDiT(nn.Module):
    def __init__(self, action_dim, horizon, condition_dim, condition_tokens,
                 depth=12, heads=8, dim=768, time_dim=128, attention_dropout=0.0,
                 qkv_bias=True, qk_norm=True):
        super().__init__()
        if dim % heads or time_dim < 4 or time_dim % 2:
            raise ValueError("dim must be divisible by heads; time_dim must be even and >= 4")
        self.action_embed = nn.Linear(action_dim, dim)
        self.action_position = nn.Parameter(torch.zeros(1, horizon, dim))
        self.condition_embed = nn.Linear(condition_dim, dim)
        self.condition_position = nn.Parameter(torch.zeros(1, condition_tokens, dim))
        self.null_condition = nn.Parameter(torch.zeros(1, 1, dim))

        def time_encoder():
            return nn.Sequential(SinusoidalPosEmb(time_dim), nn.Linear(time_dim, 4 * time_dim),
                                 nn.Mish(), nn.Linear(4 * time_dim, dim))

        self.time_embed = time_encoder()
        self.interval_embed = time_encoder()
        self.time_projection = nn.Linear(2 * dim, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, attention_dropout, qkv_bias, qk_norm) for _ in range(depth)])
        self.output_norm = nn.LayerNorm(dim, eps=1e-6)
        self.output = nn.Linear(dim, action_dim)
        self.apply(self._initialize)
        nn.init.normal_(self.action_position, std=0.02)
        nn.init.normal_(self.condition_position, std=0.02)
        nn.init.normal_(self.null_condition, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.modulation[-1].weight)
            nn.init.zeros_(block.modulation[-1].bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, action, t, dt, condition, drop_mask=None):
        b = action.shape[0]
        t = torch.as_tensor(t, device=action.device, dtype=action.dtype).reshape(-1).expand(b)
        dt = torch.as_tensor(dt, device=action.device, dtype=action.dtype).reshape(-1).expand(b)
        time = self.time_projection(torch.cat((self.time_embed(t), self.interval_embed(dt)), dim=-1))
        context = self.condition_embed(condition)
        if drop_mask is not None:
            context = torch.where(drop_mask.reshape(b, 1, 1), self.null_condition, context)
        context = context + self.condition_position
        x = self.action_embed(action) + self.action_position
        for block in self.blocks:
            x = block(x, time, context)
        return self.output(self.output_norm(x))
