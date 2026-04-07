import re

from datasets import load_dataset

from config import DATASET_NAME
from svg_validator import svg_validator


alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""


def extract_svg(text):
    match = re.search(r'<generated_svg>(.*?)</generated_svg>', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def formatting_prompts_func(data, tokenizer):
    instruction = 'Generate svg code for an image that looks like:'
    inputs = data["prompt"]
    outputs = data["completion"]
    EOS_TOKEN = tokenizer.eos_token
    texts = []
    for input, output in zip(inputs, outputs):
        text = alpaca_prompt.format(instruction, input.split('Generate svg code for an image that looks like:')[1], output) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}


def is_valid_data(data):
    svg_code = extract_svg(data['text'])
    try:
        svg_validator.validate_svg(svg_code)
        return True
    except:
        return False


def load_filtered_dataset(tokenizer):
    dataset = load_dataset(DATASET_NAME, split="train")
    dataset = dataset.map(lambda d: formatting_prompts_func(d, tokenizer), batched=True)
    return dataset.filter(is_valid_data)
