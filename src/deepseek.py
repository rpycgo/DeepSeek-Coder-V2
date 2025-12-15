import torch
import torch.nn as nn

from src.layers.decoder import DeepSeekDecoderBlock, RMSNorm


class DeepSeekMoEModel(nn.Module):
    def __init__(
            self,
            num_layers,
            dim,
            n_heads,
            n_kv_heads,
            n_experts,
            k_active,
            k_shared,
            vocab_size,
            d_ff_ratio,
            max_seq_len
            ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, dim)

        self.layers = nn.ModuleList([
            DeepSeekDecoderBlock(dim, n_heads, n_kv_heads, n_experts, k_active, k_shared, d_ff_ratio, max_seq_len)
            for _ in range(num_layers)
        ])

        self.final_norm = RMSNorm(dim)

        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids, labels=None):
        seq_len = input_ids.size(1)

        causal_mask = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device)
        )
        causal_mask = causal_mask.view(1, 1, seq_len, seq_len)

        x = self.embedding(input_ids)

        total_moe_loss = 0.0
        for layer in self.layers:
            x, moe_loss = layer(x, attention_mask=causal_mask)
            total_moe_loss += moe_loss

        x = self.final_norm(x)

        logits = self.lm_head(x)

        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = nn.CrossEntropyLoss()
            clm_loss = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))

            total_loss = clm_loss + total_moe_loss

            return (total_loss, logits)

        return logits, total_moe_loss
