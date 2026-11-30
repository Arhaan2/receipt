"""Check that the downloadable held-out records substantiate every published score."""

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from receipt.evaluation import aggregate


def test_published_records_match_training_and_all_policy_summaries():
    study = Path(__file__).resolve().parents[1] / "experiments" / "first-agent"
    evaluation = json.loads((study / "evaluation.json").read_text(encoding="utf-8"))
    training = (study / "training.json").read_bytes()
    records = gzip.decompress((study / "episodes.jsonl.gz").read_bytes())
    assert hashlib.sha256(training).hexdigest() == evaluation["training_sha256"]
    assert hashlib.sha256(records).hexdigest() == evaluation["episodes_sha256"]

    grouped = defaultdict(list)
    for line in records.splitlines():
        row = json.loads(line)
        grouped[row["policy"], row["group"]].append(row)
    summaries = {
        (policy, group): metrics
        for policy, groups in evaluation["policies"].items()
        for group, metrics in groups.items()
    }
    assert {key: aggregate(rows) for key, rows in grouped.items()} == summaries
