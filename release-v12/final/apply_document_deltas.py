"""Apply verified v1.2 per-document score changes to the original release cache."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("original_cache", type=Path, help="Extracted document-cache-* artifacts from run 48395889156")
parser.add_argument("destination", type=Path)
args = parser.parse_args()
args.destination.mkdir(parents=True, exist_ok=True)
manifest = json.loads((root / "summary.json").read_text(encoding="utf-8"))
hashes = json.loads((root / "baseline-cache-sha256.json").read_text(encoding="utf-8"))
patches = defaultdict(dict)
with gzip.open(root / "document-deltas.json.gz", "rt", encoding="utf-8") as stream:
    for row in json.load(stream):
        doc = row["document"]
        filename = f"{row['pipeline']}--{doc.split('/')[0]}.json.gz"
        assert doc not in patches[filename]
        patches[filename][doc] = row

for filename, digest in hashes.items():
    source, = args.original_cache.rglob(filename)
    assert source.resolve() != (args.destination / filename).resolve()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, source
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        packet = json.load(stream)
    assert packet["references"] == manifest["references"] and packet["submissions"] == manifest["predictions"]
    for doc, row in patches.pop(filename, {}).items():
        old = packet["documents"][doc]
        assert old["source"] == row["source"]
        old.update(scores=row["scores"], confidence=row["confidence"])
    packet["scorer"] = manifest["scorer"]
    with gzip.open(args.destination / filename, "wt", encoding="utf-8") as stream:
        json.dump(packet, stream, separators=(",", ":"))
assert len(hashes) == 219 and len(patches) == 0
