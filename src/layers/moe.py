import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepSeekMoELayer(nn.Module):
    def __init__(self, d_model, n_experts, k_active, k_shared, d_ff_ratio):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.k_active = k_active
        self.k_shared = k_shared
        self.d_ff_ratio = d_ff_ratio

        self.gate = nn.Linear(d_model, n_experts)
        self.shared_experts = nn.ModuleList([
            self._make_expert(d_model) for _ in range(k_shared)
        ])

        self.routed_experts = nn.ModuleList([
            self._make_expert(d_model)
            for _
            in range(n_experts - k_shared)
        ])

    def _make_expert(self, d_model):
        d_ff = int(d_model * (eval(self.d_ff_ratio)))

        return nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        batch, seq_len, dim = x.shape
        x_flat = x.reshape(-1, dim)

        shared_output = torch.zeros_like(x_flat)
        for expert in self.shared_experts:
            shared_output += expert(x_flat)

        routed_experts_logits = self.gate(x_flat)
        top_k_weights, top_k_indices = torch.topk(routed_experts_logits, self.k_active)
        top_k_weights = F.softmax(top_k_weights, dim=-1)

        final_routed_output = torch.zeros_like(x_flat)

        # [ACTUAL DISTRIBUTED IMPLEMENTATION NOTES (e.g., DeepSpeed/Megatron-LM)]
        # --------------------------------------------------------------------------------
        # 1. Token Dispatch (All-to-All Communication - "Scatter"):
        #    - The model uses the 'top_k_indices' to determine which tokens go to which expert.
        #    - Since experts are typically sharded across multiple GPUs (Expert Parallelism),
        #      an 'All-to-All' collective operation is executed.
        #    - This sends the input tensor 'x_flat' 
        #      slice to the specific GPU that hosts the selected expert.
        #
        # 2. Expert Local Computation:
        #    - Each GPU performs FFN computation only for the tokens
        #      it received and for its local experts.
        #
        # 3. Result Gather (All-to-All Communication - "Gather"):
        #    - A second 'All-to-All' operation is performed to gather the expert outputs back
        #      to the original GPU of the token.
        #
        # 4. Final Weighted Sum:
        #    - The normalized weights (top_k_weights) are multiplied
        #      by the gathered outputs and summed.
        # --------------------------------------------------------------------------------

        # SIMPLIFIED CONCEPTUAL IMPLEMENTATION
        # Simulating Routing on a Single Device
        for i in range(self.k_active):
            expert_idx = top_k_indices[:, i]
            weight_idx = top_k_weights[:, i]

            for j, expert in enumerate(self.routed_experts):
                mask = (expert_idx == j)

                if mask.any():
                    input_to_expert = x_flat[mask]
                    output_from_expert = expert(input_to_expert)

                    final_routed_output[mask] += (output_from_expert * weight_idx[mask].unsqueeze(1))

        final_output = shared_output + final_routed_output

        L_load = self._calculate_load_loss(routed_experts_logits)

        return x + final_output.view(batch, seq_len, dim), L_load

    def _calculate_load_loss(self, gate_logits):
        importance = gate_logits.sum(dim=0)
        mean_importance = torch.mean(importance)
        cv_importance = torch.std(importance) / (mean_importance + 1e-5)
        L_importance = 0.01 * cv_importance.pow(2)

        P_i = F.softmax(gate_logits, dim=-1)

        L_load_approx = 0.01 * P_i.pow(2).mean()

        final_loss = L_importance + L_load_approx

        return final_loss
