"""Export location metadata for the generated embedding dataset.

Reads metadata from ../embeddings/random_samples/metadata.csv and source
records from Caption Generation Kit/data/queries/*.json. Writes
../embeddings/random_samples/locations.json.
"""
import ast
import csv
import glob
import json
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = KIT_DIR.parent
METADATA = PROJECT_DIR / "embeddings" / "random_samples" / "metadata.csv"
QUERIES = KIT_DIR / "data" / "queries"
OUT = PROJECT_DIR / "embeddings" / "random_samples" / "locations.json"


def main():
    if not METADATA.is_file():
        raise SystemExit(f"Metadata not found: {METADATA}. Run generate_embeddings.py first.")
    if not QUERIES.is_dir():
        raise SystemExit(f"Query JSON directory not found: {QUERIES}")

    with METADATA.open(encoding="utf-8-sig", newline="") as f:
        ids = [row["image_id"] for row in csv.DictReader(f) if row.get("image_id")]
    wanted = set(ids)
    locations = {}

    for filename in sorted(glob.glob(str(QUERIES / "*.json"))):
        path = Path(filename)
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARNING] Skipping {path.name}: {exc}")
            continue
        if not isinstance(records, list):
            print(f"[WARNING] Skipping {path.name}: expected a JSON array")
            continue

        for record in records:
            if not isinstance(record, dict):
                continue
            image_id = record.get("id")
            if image_id not in wanted or image_id in locations:
                continue
            location = record.get("location")
            if isinstance(location, str):
                try:
                    location = ast.literal_eval(location)
                except (ValueError, SyntaxError):
                    continue
            props = ((location or {}).get("geojson") or {}).get("properties") or {}
            centroid = props.get("centroid")
            if not isinstance(centroid, dict) or "lat" not in centroid or "lon" not in centroid:
                continue
            locations[image_id] = {
                "name": props.get("name", ""),
                "scope": props.get("scope", ""),
                "lat": round(float(centroid["lat"]), 7),
                "lon": round(float(centroid["lon"]), 7),
            }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({image_id: locations[image_id] for image_id in ids if image_id in locations}, indent=2), encoding="utf-8")
    print(f"{len(locations)}/{len(ids)} metadata records located -> {OUT}")


if __name__ == "__main__":
    main()
