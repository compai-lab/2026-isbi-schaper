import json
import random
from utils.config import set_seed

def load_prompt_json(path: str) -> dict:
    """Load a JSON file containing label prompts."""
    with open(path, "r") as f:
        assert path.endswith(".json"), "Prompt file must be a JSON file"
        return json.load(f)


def sample_prompts(labels, label_sentences, seed, n=1):
    """Sample n prompts for each label."""
    set_seed(seed)
    sampled = {}
    for label in labels:
        entry = label_sentences.get(label)
        if isinstance(entry, list):
            sampled[label] = random.sample(entry, min(n, len(entry)))
        elif isinstance(entry, str):
            sampled[label] = [entry]
        else:
            raise ValueError(f"Prompt for '{label}' must be str or list[str], got {type(entry)}")
    return sampled