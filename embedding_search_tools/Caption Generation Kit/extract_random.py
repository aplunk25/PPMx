"""Extract a requested number of unique image-caption pairs from query exports.

Source JSON: Caption Generation Kit/data/queries/
Generated CSV: ../data/random_samples.csv

Examples:
    py extract_random.py --samples 100
    py extract_random.py --samples 3500
    py extract_random.py --samples all
"""
import argparse
import csv
import glob
import json
import random
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = KIT_DIR.parent
DEFAULT_QUERY_PATTERN = KIT_DIR / "data" / "queries" / "*.json"
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "random_samples.csv"


def resolve_from(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def extract_entries(json_file: Path):
    """Read all image-caption records from one query JSON file."""
    with json_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    entries = []

    def visit(obj):
        if isinstance(obj, dict):
            if "id" in obj and "caption_en" in obj:
                image_id = obj.get("id")
                caption = obj.get("caption_en")
                if image_id and caption:
                    entries.append({
                        "image_id": str(image_id),
                        "image_path": f"data/images/{image_id}",
                        "caption": str(caption),
                        "query_file": json_file.name,
                    })
            else:
                for value in obj.values():
                    visit(value)
        elif isinstance(obj, list):
            for item in obj:
                visit(item)

    visit(data)
    print(f"{json_file.name}: found {len(entries)} records")
    return entries


def main():
    parser = argparse.ArgumentParser(
        description="Extract a random sample of unique Pompeii image-caption pairs."
    )
    parser.add_argument(
        "json_files", nargs="*",
        help="Optional JSON paths or wildcard patterns. Defaults to all kit data/queries/*.json.",
    )
    parser.add_argument(
        "--output", default=str(DEFAULT_OUTPUT),
        help="CSV output path (relative paths are rooted at the project directory).",
    )
    parser.add_argument(
        "--samples", default="10", metavar="N|all",
        help="Total number of unique records to select across ALL JSON files, or 'all' for every record (default: 10).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed; use --seed -1 for a different sample each run.",
    )
    args = parser.parse_args()

    sample_all = args.samples.lower() == "all"
    if not sample_all:
        try:
            sample_count = int(args.samples)
        except ValueError:
            parser.error("--samples must be a positive integer or 'all'")
        if sample_count < 1:
            parser.error("--samples must be at least 1, or use 'all'")

    rng = random.Random(None if args.seed == -1 else args.seed)
    patterns = args.json_files or [str(DEFAULT_QUERY_PATTERN)]
    files = set()
    for pattern in patterns:
        pattern_path = resolve_from(KIT_DIR, pattern)
        matches = glob.glob(str(pattern_path))
        if not matches and Path(pattern).is_file():
            matches = [str(Path(pattern).resolve())]
        if not matches:
            print(f"WARNING: no JSON files matched: {pattern}")
        files.update(str(Path(match).resolve()) for match in matches)

    json_paths = [Path(p) for p in sorted(files) if Path(p).is_file()]
    if not json_paths:
        raise SystemExit(f"ERROR: no query JSON files found. Expected: {DEFAULT_QUERY_PATTERN}")

    print(f"\nProcessing {len(json_paths)} JSON files...\n")
    unique_by_id = {}
    for json_path in json_paths:
        for row in extract_entries(json_path):
            # Keep the first occurrence of each image ID so the requested count
            # represents unique images rather than duplicate query-export rows.
            unique_by_id.setdefault(row["image_id"], row)

    all_entries = list(unique_by_id.values())
    available = len(all_entries)
    if sample_all:
        selected = all_entries
    else:
        if sample_count > available:
            print(
                f"WARNING: requested {sample_count:,} records, but only "
                f"{available:,} unique records are available. Selecting all available records."
            )
        selected = rng.sample(all_entries, min(sample_count, available))

    output_path = resolve_from(PROJECT_DIR, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_id", "image_path", "caption", "query_file"]
        )
        writer.writeheader()
        writer.writerows(selected)

    print("\nExtraction complete")
    print(f"JSON files processed: {len(json_paths)}")
    print(f"Unique records available: {available:,}")
    print(f"Unique records selected: {len(selected):,}")
    print(f"CSV saved to: {output_path}")


if __name__ == "__main__":
    main()
