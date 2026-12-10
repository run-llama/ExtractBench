"""Regenerate the release CSV from the verified v1.2 document cache."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
import public_replay

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cache", type=Path)
parser.add_argument("input_csv", type=Path, help="leaderboard.csv from #227")
parser.add_argument("output_csv", type=Path)
args = parser.parse_args()
manifest = json.loads((root / "summary.json").read_text(encoding="utf-8"))
public_replay.SCORER = manifest["scorer"]
with args.input_csv.open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == len({row["Pipeline"] for row in rows}) == 73
for row in rows:
    row.update(public_replay.from_cache(row, args.cache))
with args.output_csv.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
assert hashlib.sha256(args.output_csv.read_bytes()).hexdigest() == manifest["csv_sha256"]
