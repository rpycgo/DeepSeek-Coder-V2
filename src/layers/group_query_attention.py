import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedQueryAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            num_kv_heads: int,
            dropout_p: float = 0.0,
        ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.dropout = nn.Dropout(dropout_p)

        if num_heads % num_kv_heads != 0:
            raise ValueError('num_heads must be divisible by num_kv_heads for GQA.')

        self.num_groups = num_heads // num_kv_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.num_kv_heads * self.head_dim, bias=False)

        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        batch, seq_len, dim = x.shape

        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)

        k = self.k_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)

        if self.num_groups > 1:
            k = k.unsqueeze(3).repeat(1, 1, 1, self.num_groups, 1)
            v = v.unsqueeze(3).repeat(1, 1, 1, self.num_groups, 1)

            k = k.reshape(batch, seq_len, self.num_heads, self.head_dim)
            v = v.reshape(batch, seq_len, self.num_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_weights = torch.matmul(q, k.transpose(2, 3)) / torch.sqrt(self.head_dim)

        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(batch, seq_len, dim)

        output = self.o_proj(attn_output)

        return output
