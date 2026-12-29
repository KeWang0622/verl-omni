"""Paired comparison of two held-out dumps (<step>.jsonl of the trainer's validation): the same prompts at two steps.

Prints, per reward, the two means, the mean per-prompt difference with a 95 % bootstrap interval over prompts
(10,000 resamples, seed 0) and the share of prompts that went up.
    python3 heldout_paired.py 0.jsonl 30.jsonl
"""

import json
import random
import sys

KEYS = ["reward", "reward/video_align", "reward/hpsv3", "reward/audiobox", "reward/clap", "reward/desync"]


def load(path):
    rows = [json.loads(line) for line in open(path)]
    by_prompt = {r["input"]: r for r in rows}
    assert len(by_prompt) == len(rows), f"{path}: duplicate prompts"
    return by_prompt


def compare(path_a, path_b):
    """Per reward: (name, mean at a, mean at b, mean per-prompt difference, interval low, interval high, prompts up, n)."""
    a, b = load(path_a), load(path_b)
    assert a.keys() == b.keys(), "the two dumps hold different prompts"
    prompts = sorted(a)
    n = len(prompts)
    rng = random.Random(0)
    out = []
    for k in KEYS:
        d = [b[p][k] - a[p][k] for p in prompts]
        boots = sorted(sum(rng.choices(d, k=n)) / n for _ in range(10000))
        out.append(
            (
                k.split("/")[-1],
                sum(a[p][k] for p in prompts) / n,
                sum(b[p][k] for p in prompts) / n,
                sum(d) / n,
                boots[250],
                boots[9749],
                sum(x > 0 for x in d),
                n,
            )
        )
    return out


def main():
    rows = compare(sys.argv[1], sys.argv[2])
    print(f"n={rows[0][-1]}  {sys.argv[1]} -> {sys.argv[2]}")
    for name, mean_a, mean_b, mean, low, high, up, n in rows:
        print(f"{name:12s} {mean_a:8.3f} -> {mean_b:8.3f}   diff {mean:+.3f}  95% [{low:+.3f}, {high:+.3f}]   up {up}/{n}")


if __name__ == "__main__":
    main()
