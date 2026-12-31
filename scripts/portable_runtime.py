"""Embedded tiktoken 0.12 vocabularies for portable wheels. See NOTICE."""
from functools import lru_cache
from importlib.resources import files
import json

import tiktoken


@lru_cache(maxsize=2)
def load(profile):
    root = files(__package__)
    config = json.loads(root.joinpath("profiles.json").read_bytes())[profile]
    data = root.joinpath(profile + ".ranks").read_bytes()
    ranks = {}
    pos = 0
    for rank in range(config["count"]):
        n = data[pos]
        pos += 1
        ranks[data[pos:pos + n]] = rank
        pos += n
    if pos != len(data) or len(ranks) != config["count"]:
        raise ValueError("invalid packaged vocabulary")
    return tiktoken.Encoding(profile, pat_str=config["pattern"], mergeable_ranks=ranks,
                             special_tokens=config["special"])
