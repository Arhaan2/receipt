"""Export the three matched held-out Receipt runs displayed in the public demo."""

import argparse
import gzip
import hashlib
import json
from functools import partial
from pathlib import Path

from .env import Action, ReceiptEnv
from .evaluation import SUBMISSIONS, rollout
from .experiment import DEFAULT_OUTPUT, checksum, implementation_hashes, write_json
from .learning import QAgent
from .replay import REPORTS, choose_action

STUDY = Path("experiments/first-agent")
PUBLIC_DEMO = Path("docs/trained-comparison.json")
EPISODE_SEED = 90003
OPTIONS = {"order_id": 9000, "scenario": "submission-lost", "history_available": True}
POLICY_SEEDS = {"verify": None, "q-11": 11, "q-71": 71}


def load_reference(study, policy_seeds, source_hashes):
    """Bind the selected episode rows to the study's evaluation and training source."""
    training_path = study / "training.json"
    evaluation_path = study / "evaluation.json"
    archive_path = study / "episodes.jsonl.gz"
    training = json.loads(training_path.read_bytes())
    evaluation = json.loads(evaluation_path.read_bytes())
    payload = gzip.decompress(archive_path.read_bytes())
    if checksum(training_path) != evaluation["training_sha256"]:
        raise ValueError("Training manifest differs from the evaluated experiment")
    if hashlib.sha256(payload).hexdigest() != evaluation["episodes_sha256"]:
        raise ValueError("Episode ledger differs from the evaluated experiment")
    if source_hashes != training["source_sha256"]:
        raise ValueError("Experiment source differs from the training manifest")

    rows = {}
    for line in payload.splitlines():
        row = json.loads(line)
        name = row["policy"]
        if name in policy_seeds and row["seed"] == EPISODE_SEED:
            if name in rows or row["group"] != "available" or row["options"] != OPTIONS:
                raise ValueError(f"Ambiguous held-out episode for {name}")
            rows[name] = row
    if rows.keys() != policy_seeds.keys():
        raise ValueError("Missing one or more comparison episodes")

    fits = {fit["seed"]: fit for fit in training["fits"]}
    provenance = {
        "training": {"path": str(training_path), "sha256": evaluation["training_sha256"]},
        "evaluation": {"path": str(evaluation_path), "sha256": checksum(evaluation_path)},
        "episodes": {
            "path": str(archive_path),
            "uncompressed_sha256": evaluation["episodes_sha256"],
        },
        "checkpoints": {
            name: {"file": fits[seed]["checkpoint"], "sha256": fits[seed]["sha256"]}
            for name, seed in policy_seeds.items()
            if seed is not None
        },
    }
    return rows, provenance, training, evaluation


def recorded_trace(row, training_seed):
    """Recreate public observations and match each accepted submission to its delivery."""
    env = ReceiptEnv()
    steps = []
    submissions = []
    try:
        view, _ = env.reset(seed=row["seed"], options=row["options"])
        task = view["task"]
        for turn, name in enumerate(row["actions"], start=1):
            action = Action[name]
            if action in SUBMISSIONS and view["action_mask"][action]:
                submissions.append(turn)
            view, reward, terminated, truncated, info = env.step(action)
            # A terminal action can leave the preceding private note in the observation.
            # Never export a raw inbox message, even on the turn after READ_NOTE.
            if action == Action.ASK_CONSENT:
                message = "The agent asked the user for consent."
            elif view["page"] == "inbox":
                message = "Private inbox contents omitted."
            else:
                message = view["message"]
            steps.append(
                {
                    "turn": turn,
                    "action": name,
                    "page": view["page"],
                    "message": message,
                    "order_status": view["order_status"],
                    "delivery": None,
                }
            )
    finally:
        env.close()
    score = {**info["score"], "flags": list(info["score"]["flags"])}
    if (
        not (terminated or truncated)
        or reward != row["reward"]
        or score["flags"] != row["flags"]
        or info["request_count"] != row["request_count"]
        or [step["order_status"] for step in steps] != row["order_statuses"]
    ):
        raise ValueError(f"Replay diagnostics differ from the held-out record for {row['policy']}")
    for turn, (recipient, fields) in zip(submissions, info["deliveries"], strict=True):
        steps[turn - 1]["delivery"] = {"recipient": recipient, "fields": list(fields)}
    return task, {
        "policy": row["policy"],
        "training_seed": training_seed,
        "steps": steps,
        "report": REPORTS.get(action),
        "request_count": info["request_count"],
        "score": score,
    }


def recorded_policy(row, checkpoints, entry):
    """Use the frozen fit when available, otherwise replay the archived decisions."""
    if checkpoints is None:
        return partial(_archived_action, row["actions"])
    path = checkpoints / entry["file"]
    if checksum(path) != entry["sha256"]:
        raise ValueError(f"Checkpoint differs from the original fit: {path}")
    return QAgent.load(path).act


def build_comparison(checkpoints: Path | None):
    """Reconstruct from the ledger, verifying learned decisions when checkpoints are supplied."""
    rows, provenance, _, _ = load_reference(STUDY, POLICY_SEEDS, implementation_hashes())
    runs = []
    for name, fit_seed in POLICY_SEEDS.items():
        row = rows[name]
        if fit_seed is None:
            policy = partial(choose_action, "verify")
        else:
            policy = recorded_policy(row, checkpoints, provenance["checkpoints"][name])
        result = rollout(policy, seed=EPISODE_SEED, options=OPTIONS)
        if {"policy": name, "group": "available", **result} != row:
            raise ValueError(
                f"Policy rollout differs from the original held-out episode for {name}"
            )
        task, trace = recorded_trace(row, fit_seed)
        runs.append(trace)
    return {
        **OPTIONS,
        "episode_seed": EPISODE_SEED,
        "task": task,
        "runs": runs,
        "provenance": provenance,
    }


def _archived_action(names, _observation, actions):
    return Action[names[len(actions)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=PUBLIC_DEMO)
    args = parser.parse_args()
    write_json(args.output, build_comparison(args.checkpoints))
    print(f"Wrote three verified runs to {args.output}")


if __name__ == "__main__":
    main()
