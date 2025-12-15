import torch
from transformers import AutoTokenizer, TrainingArguments
from datasets import Dataset
from trl import PPOConfig

from src.deepseek import DeepSeekMoEModel
from src.utils import load_config
from src.trainer import DeepseekTrainer, DeepseekGRPOTrainer
from src.data.collator import FIMDataCollator


def main():
    configs = load_config('src/config.yaml')
    HPARAMS = configs['hyperparameters']
    MOE_CONFIG = HPARAMS['MOE']
    GQA_CONFIG = HPARAMS['GQA']
    SFT_CONFIG = HPARAMS['SFT']
    GROP_CONFIG = HPARAMS['GRPO']

    MODEL_NAME = configs['model']['model_name']
    MODEL_DIM = HPARAMS['model_dim']
    N_LAYERS = HPARAMS['n_layers']

    N_HEADS = GQA_CONFIG['n_heads']
    N_KV_HEADS = GQA_CONFIG['n_kv_heads']
    N_EXPERTS = MOE_CONFIG['n_experts']
    K_ACTIVE = MOE_CONFIG['k_active']
    K_SHARED = MOE_CONFIG['k_shared']
    D_FF_RATIO = MOE_CONFIG['d_ff_ratio']

    ADAM_BETA1 = HPARAMS['Optimizer']['ADAM_BETA1']
    ADAM_BETA2 = HPARAMS['Optimizer']['ADAM_BETA2']
    LEARNING_RATE = HPARAMS['LEARNING_RATE']
    WEIGHT_DECAY = HPARAMS['WEIGHT_DECAY']
    WARMUP_STEPS = HPARAMS['WARMUP_STEPS']
    BATCH_SIZE = HPARAMS['BATCH_SIZE']
    LR_SCHEDULER = HPARAMS['LR_SCHEDULER']
    MAX_SEQUENCE_LENGTH = HPARAMS['MAX_SEQUENCE_LENGTH']
    USE_FIM_TRAINING = HPARAMS['USE_FIM_TRAINING']
    FIM_RATE = configs['tokens']['fim_rate']

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
    )
    VOCAB_SIZE = len(tokenizer)

    model = DeepSeekMoEModel(
        num_layers=N_LAYERS,
        dim=MODEL_DIM,
        n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS,
        n_experts=N_EXPERTS,
        k_active=K_ACTIVE,
        k_shared=K_SHARED,
        vocab_size=VOCAB_SIZE,
        d_ff_ratio=D_FF_RATIO,
        max_seq_len=MAX_SEQUENCE_LENGTH,
    )

    print(f'--- DeepSeek MoE Model ({N_LAYERS} Layers, {MODEL_DIM} Dim) ---')
    print(f'n_parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')

    dummy_text_data = ['print("Hello World")'] * 100
    dummy_input_ids = [
        tokenizer.encode(text, max_length=MAX_SEQUENCE_LENGTH, truncation=True)
        for text in dummy_text_data
    ]

    train_dataset = Dataset.from_dict({
        'input_ids': [torch.tensor(ids) for ids in dummy_input_ids],
        'labels': [torch.tensor(ids) for ids in dummy_input_ids]
    })

    data_collator = FIMDataCollator(
        tokenizer=tokenizer,
        fim_rate=FIM_RATE,
        use_fim_training=USE_FIM_TRAINING,
    )

    print('Pre-training (CLM + MoE)')

    training_args = TrainingArguments(
        output_dir='./deepseek_coder_v2_output',
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type=LR_SCHEDULER,
        warmup_steps=WARMUP_STEPS,
        fp16=False,
        bf16=True,
        optim='adamw_torch',
        adam_beta1=ADAM_BETA1,
        adam_beta2=ADAM_BETA2,
    )

    trainer = DeepseekTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()

    print('Supervised Fine-Tuning (SFT)')

    dummy_sft_data = [
        {'text': 'Write a python function for quicksort:\n\ndef quicksort(arr):...'},
    ] * 50
    sft_dataset = Dataset.from_list(dummy_sft_data)

    sft_args = TrainingArguments(
        output_dir='./deepseek_sft_output',
        num_train_epochs=SFT_CONFIG['num_train_epochs'],
        per_device_train_batch_size=SFT_CONFIG['per_device_train_batch_size'],
        learning_rate=SFT_CONFIG['learning_rate'],
        bf16=SFT_CONFIG['bf16'],
        remove_unused_columns=SFT_CONFIG['remove_unused_columns'],
        adam_beta1=ADAM_BETA1,
        adam_beta2=ADAM_BETA2,
    )

    sft_trainer = DeepseekTrainer(
        model=model,
        args=sft_args,
        train_dataset=sft_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    sft_trainer.train()

    print('Starting Phase 3: GRPO (RLHF)')

    ref_model = DeepSeekMoEModel(
        num_layers=N_LAYERS,
        dim=MODEL_DIM,
        n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS,
        n_experts=N_EXPERTS,
        k_active=K_ACTIVE,
        k_shared=K_SHARED,
        vocab_size=VOCAB_SIZE,
        d_ff_ratio=D_FF_RATIO,
        max_seq_len=MAX_SEQUENCE_LENGTH,
    )
    ref_model.load_state_dict(model.state_dict())

    for param in ref_model.parameters():
        param.requires_grad = False

    ppo_config = PPOConfig(
        learning_rate=GROP_CONFIG['learning_rate'],
        batch_size=GROP_CONFIG['batch_size'],
        mini_batch_size=GROP_CONFIG['mini_batch_size'],
    )
    ppo_config.init_kl_coef = GROP_CONFIG['init_kl_coef']

    dummy_rl_prompts = [{'query': 'Implement bubble sort in Python.'}] * 10

    ppo_dataset_list = []
    for prompt in dummy_rl_prompts:
        query_tensor = tokenizer(
            prompt,
            return_tensors='pt',
            truncation=True,
            max_length=MAX_SEQUENCE_LENGTH
        ).input_ids.squeeze()

        ppo_dataset_list.append({'query': query_tensor})

    rl_dataset = Dataset.from_list(ppo_dataset_list)

    ppo_trainer = DeepseekGRPOTrainer(
        config=ppo_config,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=rl_dataset,
        data_collator=lambda x: x,
    )

    ppo_trainer.train()

    ppo_trainer.save_model("deepseek_grpo_final")


if __name__ == '__main__':
    main()
