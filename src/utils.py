import yaml
from transformers import AutoTokenizer


def load_config(config_path='config.yaml'):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    return config


def tokenize_function(examples, MODEL_NAME, MAX_SEQUENCE_LENGTH):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    return tokenizer(
        examples['text'],
        truncation=True,
        max_length=MAX_SEQUENCE_LENGTH,
    )
