"""Per-prompt scores of the 96 unseen prompts at every scored step, as one CSV (the file published with #1106).

    python heldout_csv.py heldout_96.parquet heldout_rows.json <dir with <step>.jsonl> out.csv 0 30 60 90 120 150

Needs pandas (the PR venv). The rows keep the order of the parquet, which is the order of heldout_rows.json.
"""

import csv
import json
import sys

import pandas as pd

REWARDS = ("combined", "video_align", "hpsv3", "audiobox", "clap", "desync")


def main():
    parquet, rows_json, dumps, out, *steps = sys.argv[1:]
    frame = pd.read_parquet(parquet)
    meta = json.load(open(rows_json))
    assert len(frame) == len(meta["rows"]) and [str(u) for u in meta["uids"]] == [str(u) for u in frame["uid"]]
    scores = {}
    for step in steps:
        dump = {}
        for line in open(f"{dumps}/{step}.jsonl"):
            row = json.loads(line)
            dump[row["input"]] = row
        assert len(dump) == len(frame), f"step {step}: {len(dump)} distinct prompts"
        scores[step] = dump
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["train_parquet_row", "uid", "category"] + [f"step{step}_{name}" for step in steps for name in REWARDS]
        )
        for row_index, (_, row) in zip(meta["rows"], frame.iterrows()):
            prompt = row["prompt"][0]["content"]
            cells = [row_index, row["uid"], row["extra_info"]["category"]]
            for step in steps:
                hit = scores[step][prompt]
                cells += [f"{hit['reward']:.4f}"] + [f"{hit[f'reward/{name}']:.4f}" for name in REWARDS[1:]]
            writer.writerow(cells)
    print(f"{out}: {len(frame)} prompts x {len(steps)} steps")


if __name__ == "__main__":
    main()
