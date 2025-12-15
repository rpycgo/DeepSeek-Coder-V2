import torch.nn as nn
from transformers import Trainer
from trl import PPOTrainer


class DeepseekTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        outputs = model(**inputs)

        total_loss = outputs[0] if isinstance(outputs, tuple) else outputs.loss

        output = (total_loss, outputs) if return_outputs else total_loss

        return output


class DeepseekGRPOTrainer(PPOTrainer):
    def step(self, queries, responses, scores):
        return super().step(queries, responses, scores)
