import re


def parse_weighted_prompt(prompt: str) -> str:
    """Convert [text:weight] syntax to compel's (text)weight syntax."""
    pattern = r"\[([^:\]]+):([0-9]*\.?[0-9]+)\]"
    return re.sub(pattern, r"(\1)\2", prompt)
