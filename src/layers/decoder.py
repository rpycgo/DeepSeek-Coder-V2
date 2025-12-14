import torch
import torch.nn as nn

from src.layers.moe import DeepSeekMoELayer
from src.layers.group_query_attention import GroupedQueryAttention


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight

class DeepSeekDecoderBlock(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, n_experts, k_active, k_shared, d_ff_ratio, max_seq_len=4096):
        super().__init__()

        self.norm1 = RMSNorm(dim)
        self.attn = GroupedQueryAttention(dim, n_heads, n_kv_heads, max_seq_len)

        self.norm2 = RMSNorm(dim)
        self.moe = DeepSeekMoELayer(dim, n_experts, k_active, k_shared, d_ff_ratio)

    def forward(self, x, attention_mask=None):
        residual = x
        x_norm = self.norm1(x)

        attn_output = self.attn(x_norm, mask=attention_mask)
        x = residual + attn_output

        residual = x
        x_norm = self.norm2(x)

        moe_output, moe_loss = self.moe(x_norm)

        x = residual + moe_output

        return x, moe_loss
