"""Optional bounded sampler for the original real vs AI corpus."""

import argparse
import json
from itertools import islice
from pathlib import Path

from PIL import ImageOps

CORPUS = "Zitacron/real-vs-ai-corpus"
REVISION = "16dc789f7e6703a9cc3a9e9a19aca179d6f8a072"


def export(rows, output, per_class, max_rows):
    counts = {"real": 0, "ai": 0}
    output.mkdir(parents=True, exist_ok=False)
    for name in counts:
        (output / name).mkdir()
    with (output / "sources.jsonl").open("w", encoding="utf-8") as manifest:
        for row in islice(rows, max_rows):
            label = row["label"]
            if label not in (0, 1) or row["label_text"] != ("real", "ai")[label]:
                raise ValueError("Unexpected corpus label")
            name = row["label_text"]
            if counts[name] == per_class:
                continue
            file = f"{name}/{counts[name]:06}.png"
            image = ImageOps.exif_transpose(row["image"]).convert("RGB")
            image.save(output / file)
            record = {
                "file": file,
                "corpus": CORPUS,
                "revision": REVISION,
                "source": row["source_dataset"],
                "license": row["source_license"],
            }
            print(json.dumps(record), file=manifest)
            counts[name] += 1
            if min(counts.values()) == per_class:
                return counts
    raise ValueError(
        f"Partial sample in {output}: {counts}. Increase --max-rows and use a new folder"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--max-rows", type=int, default=10000)
    args = parser.parse_args()
    if args.per_class < 2 or args.max_rows < 2 * args.per_class:
        parser.error(
            "Use at least two images per class and enough rows to fill both classes"
        )
    if args.output.exists():
        parser.error("Choose a new output directory")
    try:
        from datasets import load_dataset
    except ImportError:
        parser.error(
            "Install the optional dependency with python -m pip install datasets"
        )
    rows = load_dataset(
        CORPUS, revision=REVISION, split="train", streaming=True, token=False
    )
    try:
        print(
            export(
                rows.shuffle(seed=42, buffer_size=8),
                args.output,
                args.per_class,
                args.max_rows,
            )
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
