"""Prepare Stage 1 skill reconstruction JSONL files from LittleDinoC/agent-skills."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Stage 1 reconstruction train/val JSONL files from Hugging Face agent-skills."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="LittleDinoC/agent-skills",
        help="Hugging Face dataset name or local parquet file path.",
    )
    parser.add_argument("--split", type=str, default="train", help="Dataset split to load.")
    parser.add_argument("--min-chars", type=int, default=500, help="Minimum skill content length in characters.")
    parser.add_argument("--val-size", type=int, default=250, help="Number of validation skills to hold out.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val split.")
    parser.add_argument(
        "--train-output",
        type=str,
        default="./prepare/output/stage1_train.jsonl",
        help="Output path for Stage 1 training JSONL.",
    )
    parser.add_argument(
        "--val-output",
        type=str,
        default="./prepare/output/stage1_val.jsonl",
        help="Output path for Stage 1 validation JSONL.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if os.path.isfile(args.dataset) and args.dataset.endswith(".parquet"):
        ds = load_dataset("parquet", data_files=args.dataset, split="train")
    else:
        ds = load_dataset(args.dataset, split=args.split)

    records: list[dict] = []
    for row in ds:
        content = row.get("content") or ""
        if not isinstance(content, str) or len(content) < args.min_chars:
            continue
        doc_id = str(row.get("id", "") or f"skill_{len(records)}")
        records.append(
            {
                "id": doc_id,
                "document": content,
                "metadata": {
                    "doc_id": doc_id,
                    "name": row.get("name", ""),
                    "owner": row.get("owner", ""),
                    "repo": row.get("repo", ""),
                    "skill_md_path": row.get("skill_md_path", ""),
                },
            }
        )

    rng = random.Random(args.seed)
    rng.shuffle(records)

    val_size = min(max(0, args.val_size), len(records))
    val_records = records[:val_size]
    train_records = records[val_size:]

    for path_str, items in ((args.train_output, train_records), (args.val_output, val_records)):
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"Prepared Stage 1 data from {args.dataset}: "
        f"kept={len(records)} (min_chars={args.min_chars}), "
        f"train={len(train_records)} -> {args.train_output}, "
        f"val={len(val_records)} -> {args.val_output}"
    )


if __name__ == "__main__":
    main()
