import torch.nn as nn
from transformers import Trainer


class DeepseekTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        outputs, moe_loss = model(inputs['input_ids'])

        labels = inputs.get('labels')
        shift_logits = outputs[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss_fct = nn.CrossEntropyLoss()
        clm_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        total_loss = clm_loss + moe_loss

        output = (total_loss, outputs) if return_outputs else total_loss

        return output
