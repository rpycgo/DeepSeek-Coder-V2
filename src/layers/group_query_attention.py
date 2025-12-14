import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len_cached = max_seq_len
        self.dim = dim

        t = torch.arange(self.max_seq_len_cached, dtype=torch.float32)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)

        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer('cos_cached', emb.cos().view(1, max_seq_len, 1, dim))
        self.register_buffer('sin_cached', emb.sin().view(1, max_seq_len, 1, dim))

    def rotate_half(self, x):
        x1, x2 = x[..., :self.dim // 2], x[..., self.dim // 2:]

        return torch.cat((-x2, x1), dim=-1)

    def forward(self, x, seq_len):
        cos = self.cos_cached[:, :seq_len, :, :]
        sin = self.sin_cached[:, :seq_len, :, :]

        return (x * cos) + (self.rotate_half(x) * sin)


class GroupedQueryAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            num_kv_heads: int,
            dropout_p: float = 0.0,
            max_seq_len: int = 4096,
        ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.dropout = nn.Dropout(dropout_p)
        self.rotary_embedding = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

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

        q = self.rotary_emb(q, seq_len)
        k = self.rotary_emb(k, seq_len)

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
