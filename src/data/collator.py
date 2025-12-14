import random
import torch
from transformers import DataCollatorForLanguageModeling


class FIMDataCollator(DataCollatorForLanguageModeling):
    def __init__(self, tokenizer, fim_rate, use_fim_training, mlm=False):
        super().__init__(tokenizer, mlm=mlm)
        self.tokenizer = tokenizer
        self.use_fim_training = use_fim_training
        self.fim_rate = fim_rate

        self.fim_begin_token_id = self.tokenizer.convert_tokens_to_ids("<｜fim▁begin｜>")
        self.fim_hole_token_id = self.tokenizer.convert_tokens_to_ids("<｜fim▁hole｜>")
        self.fim_end_token_id = self.tokenizer.convert_tokens_to_ids("<｜fim▁end｜>")
        self.eos_token_id = self.tokenizer.eos_token_id

        if self.fim_begin_token_id == self.tokenizer.unk_token_id:
            print('FIM special tokens must be added to the tokenizer first.')

    def _apply_fim_psm(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert input_ids.dim() == 1, 'Input to _apply_fim_psm must be a 1D tensor.'

        original_length = len(input_ids)
        if input_ids[-1].item() == self.eos_token_id:
            input_ids = input_ids[:-1]
            length = len(input_ids)
        else:
            length = original_length

        r1 = random.randint(0, length)
        r2 = random.randint(0, length)

        r_p = min(r1, r2)
        r_s = max(r1, r2)

        prefix = input_ids[:r_p]
        middle = input_ids[r_p:r_s]
        suffix = input_ids[r_s:]

        new_sequence = torch.cat([
            torch.tensor([self.fim_begin_token_id]),
            prefix,
            torch.tensor([self.fim_hole_token_id]),
            suffix,
            torch.tensor([self.fim_end_token_id]),
            middle,
            torch.tensor([self.eos_token_id])
        ])

        return new_sequence

    def __call__(self, features, return_tensors=None):
        if return_tensors is None:
            return_tensors = self.return_tensors

        batch = super().__call__(features, return_tensors='pt')

        if not self.use_fim_training:
            return batch

        input_ids = batch['input_ids']
        labels = batch['labels']

        for i in range(input_ids.size(0)):
            if random.random() < self.fim_rate:
                original_ids = input_ids[i].clone()

                new_sequence = self._apply_fim_psm(original_ids)

                max_len = input_ids.size(1)
                new_len = new_sequence.size(0)

                final_len = min(new_len, max_len)

                input_ids[i, :final_len] = new_sequence[:final_len]
                input_ids[i, final_len:] = self.tokenizer.pad_token_id

                labels[i, :final_len] = new_sequence[:final_len]
                labels[i, final_len:] = -100

        batch['input_ids'] = input_ids
        batch['labels'] = labels

        return batch
