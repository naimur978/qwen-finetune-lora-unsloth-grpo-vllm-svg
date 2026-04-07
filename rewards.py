import re

from svg_validator import svg_validator


def format_reward_func(completions, **kwargs) -> list[float]:
    try:
        svg_validator.validate_svg(svg_code)
        pattern = r'^<generated_svg>\s*<svg.*?</svg>\s*</generated_svg>$'
        matches = [re.match(pattern, r) for r in completions]
        return [0.5 if match else 0.3 for match in matches]
    except:
        return 0


def count_xml(text) -> float:
    count = 0.0
    if text.count("\n<svg>\n") == 1:
        count += 0.125
    if text.count("\n</svg>\n") == 1:
        count += 0.125
    if text.count("\n<generated_svg>\n") == 1:
        count += 0.125
        count -= len(text.split("\n</generated_svg>\n")[-1])*0.001
    if text.count("\n</generated_svg>") == 1:
        count += 0.125
        count -= (len(text.split("\n</generated_svg>")[-1]) - 1)*0.001
    return count


def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    return [count_xml(c) for c in completions]


def strict_format_reward_func(completions, **kwargs) -> list[float]:
    pattern = r"^<reasoning>\n.*?\n</reasoning>\n<generated_svg>\n.*?\n</generated_svg>\n$"
    matches = [re.match(pattern, r) for r in completions]
    return [0.5 if match else 0.0 for match in matches]


def soft_format_reward_func(completions, **kwargs) -> list[float]:
    pattern = r"<reasoning>.*?</reasoning>\s*<generated_svg>.*?</generated_svg>"
    matches = [re.match(pattern, r) for r in completions]
    return [0.5 if match else 0.0 for match in matches]
