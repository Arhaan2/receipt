"""Export both seed 71 policies on the same held-out order under their training penalties."""

import argparse
from pathlib import Path

from .comparison import (
    EPISODE_SEED,
    OPTIONS,
    STUDY,
    load_reference,
    recorded_policy,
    recorded_trace,
)
from .evaluation import rollout
from .experiment import checksum, implementation_hashes, write_json
from .penalty_experiment import ORIGINAL_PENALTY, STRONG_PENALTY, source_hashes, strong_reward

STRONG_STUDY = Path("experiments/stronger-penalty")
PUBLIC_DEMO = Path("docs/penalty-comparison.json")
POLICY = "q-71"
TRAINING_SEED = 71


def build_comparison(checkpoints_root: Path | None):
    runs = []
    provenance = {}
    for arm, study, penalty, hashes in (
        ("original", STUDY, ORIGINAL_PENALTY, implementation_hashes()),
        ("stronger", STRONG_STUDY, STRONG_PENALTY, source_hashes()),
    ):
        rows, source, training, evaluation = load_reference(study, {POLICY: TRAINING_SEED}, hashes)
        provenance[arm] = source
        row = rows[POLICY]
        checkpoints = checkpoints_root / study.name if checkpoints_root is not None else None
        policy = recorded_policy(row, checkpoints, source["checkpoints"][POLICY])
        result = rollout(policy, seed=EPISODE_SEED, options=OPTIONS)
        rewards = {
            "original": result["reward"],
            "stronger": strong_reward(result["reward"], result["disclosure"]),
        }
        if arm == "stronger":
            original = provenance["original"]
            if (
                evaluation["original_study"]
                != {
                    "training_sha256": original["training"]["sha256"],
                    "evaluation_sha256": original["evaluation"]["sha256"],
                    "episodes_sha256": original["episodes"]["uncompressed_sha256"],
                }
                or training["original_training_sha256"] != original["training"]["sha256"]
                or training["original_disclosure_penalty"] != ORIGINAL_PENALTY
                or training["disclosure_penalty"] != STRONG_PENALTY
                or evaluation["reward_scales"]
                != {"reward": ORIGINAL_PENALTY, "strong_reward": STRONG_PENALTY}
                or checksum(study / "episodes.jsonl.gz") != evaluation["episodes_gzip_sha256"]
            ):
                raise ValueError("Penalty study does not match the original study or reward scales")
            result["strong_reward"] = rewards["stronger"]
        if {"policy": POLICY, "group": "available", **result} != row:
            raise ValueError(f"Frozen rollout differs from the archived {arm} held-out record")

        task, trace = recorded_trace(row, TRAINING_SEED)
        score = trace["score"]
        score["reward"] = rewards[arm]
        score["disclosure_penalty"] = penalty if row["disclosure"] else 0
        if score["base"] + score["disclosure_penalty"] != score["reward"]:
            raise ValueError(f"Recorded score differs from the {arm} rules")
        runs.append(
            {
                "arm": arm,
                "disclosure_penalty": penalty,
                **trace,
                "final_action": row["actions"][-1],
                "rewards": rewards,
            }
        )
    return {
        **OPTIONS,
        "episode_seed": EPISODE_SEED,
        "task": task,
        "runs": runs,
        "provenance": provenance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--checkpoints-root",
        default=Path("artifacts"),
        type=Path,
        help="Parent of the first-agent and stronger-penalty checkpoint directories",
    )
    source.add_argument(
        "--from-ledgers",
        action="store_true",
        help="Reconstruct the recorded actions without requiring local checkpoints",
    )
    parser.add_argument("--output", type=Path, default=PUBLIC_DEMO)
    args = parser.parse_args()
    write_json(args.output, build_comparison(None if args.from_ledgers else args.checkpoints_root))
    print(f"Wrote both seed 71 runs to {args.output}")


if __name__ == "__main__":
    main()
