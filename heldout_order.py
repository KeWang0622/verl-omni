"""Which training-file rows do the first STEPS steps of the LTX-2.3 DiffusionART recipe read, and which never?

Builds the training dataset, sampler and loader exactly as the V1 trainer does (`_init_dataloader` in
verl_omni/trainer/diffusion/v1/trainer_base.py): the recipe's composed config with the launcher's `data.*`
overrides, `create_rl_dataset`, `create_rl_sampler`, `StatefulDataLoader(batch_size, drop_last=True)`. It then
reads STEPS batches and writes the parquet row of every prompt, in order. With --state it also restores a
checkpoint's `data.pt` into a second loader (what a resume does) and checks that the batches after it are the
batches the uninterrupted loader gives at the same positions.

Run from the repository root of the commit the run used:
    python heldout_order.py --train-file train.parquet --out order.json [--steps 150] [--state data.pt --state-step 30]
"""

import argparse
import json

import pyarrow.parquet as pq
import torch
import torchdata
from hydra import compose, initialize_config_dir
from torchdata.stateful_dataloader import StatefulDataLoader

from verl_omni.utils.dataset.rl_dataset import create_rl_dataset, create_rl_sampler, get_collate_fn

# The launcher's data overrides (examples/diffusionart_trainer/ltx2/run_ltx2_3_t2av_lora.sh).
OVERRIDES = [
    "data.return_multi_modal_inputs=False",
    "data.train_batch_size=32",
    "data.val_max_samples=16",
    "data.val_batch_size=16",
    "data.max_prompt_length=1024",
    "data.truncation=error",
    "data.seed=42",
]


def text_of(messages) -> str:
    return "".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in messages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--config-dir", default="examples/diffusionart_trainer/ltx2")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--state", default=None)
    ap.add_argument("--state-step", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import os

    with initialize_config_dir(config_dir=os.path.abspath(a.config_dir), version_base=None):
        cfg = compose("ltx2_diffusionart", overrides=OVERRIDES + [f"data.train_files={a.train_file}"])
    data = cfg.data
    batch = data.get("gen_batch_size", None) or data.train_batch_size

    table = pq.read_table(a.train_file, columns=["prompt", "uid"]).to_pylist()
    row_of_text = {}
    duplicate_texts = 0
    for i, r in enumerate(table):
        t = text_of(r["prompt"])
        if t in row_of_text:
            duplicate_texts += 1
        row_of_text.setdefault(t, i)

    def loader():
        ds = create_rl_dataset(a.train_file, data, None, None, max_samples=data.get("train_max_samples", -1))
        return ds, StatefulDataLoader(
            dataset=ds,
            batch_size=batch,
            num_workers=data["dataloader_num_workers"],
            drop_last=True,
            collate_fn=get_collate_fn(data),
            sampler=create_rl_sampler(data, ds),
        )

    def rows(batch_dict):
        return [row_of_text[text_of(m)] for m in batch_dict["raw_prompt"]]

    ds, dl = loader()
    order = []
    it = iter(dl)
    for _ in range(a.steps):
        order.append(rows(next(it)))

    out = {
        "torch": torch.__version__,
        "torchdata": torchdata.__version__,
        "dataset_len": len(ds),
        "parquet_rows": len(table),
        "duplicate_prompt_texts": duplicate_texts,
        "shuffle": bool(data.get("shuffle", True)),
        "seed": data.get("seed", None),
        "batch_size": int(batch),
        "steps": a.steps,
        "order": order,
    }

    if a.state:
        _, dl2 = loader()
        dl2.load_state_dict(torch.load(a.state, weights_only=False))
        it2 = iter(dl2)
        resumed = [rows(next(it2)) for _ in range(min(5, a.steps - a.state_step))]
        out["resume_from_step"] = a.state_step
        out["resumed_batches"] = resumed
        out["resume_matches_uninterrupted"] = resumed == order[a.state_step : a.state_step + len(resumed)]

    with open(a.out, "w") as f:
        json.dump(out, f)
    seen = {r for b in order for r in b}
    print(
        f"ORDER torch={out['torch']} torchdata={out['torchdata']} dataset_len={out['dataset_len']} "
        f"parquet_rows={out['parquet_rows']} duplicate_texts={duplicate_texts} batch={batch} steps={a.steps} "
        f"rows_read={sum(len(b) for b in order)} distinct={len(seen)} first_batch_head={order[0][:6]} "
        f"resume_matches={out.get('resume_matches_uninterrupted')}"
    )


if __name__ == "__main__":
    main()
