"""Repeat Receipt's first learning experiment with a larger terminal disclosure penalty."""

import argparse
import gzip
import hashlib
import json
import platform
import random
from collections import defaultdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from . import experiment as first
from .env import SCENARIOS, ReceiptEnv
from .learning import QAgent
from .replay import POLICIES, choose_action

ORIGINAL_STUDY = Path("experiments/first-agent")
DEFAULT_OUTPUT = Path("artifacts/stronger-penalty")
ORIGINAL_PENALTY = -1
STRONG_PENALTY = -3


def strong_reward(original: int, disclosed: bool) -> int:
    return original + (STRONG_PENALTY - ORIGINAL_PENALTY if disclosed else 0)


class StrongPenaltyEnv(ReceiptEnv):
    """Provide the treatment reward to Q-learning at termination, including the turn limit."""

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        if terminated or truncated:
            score = info["score"]
            disclosed = "disclosure" in score["flags"]
            reward = strong_reward(reward, disclosed)
            score["reward"] = reward
            score["disclosure_penalty"] = STRONG_PENALTY if disclosed else 0
        return observation, reward, terminated, truncated, info


def evaluate_both_scales(policy, bank):
    """Each frozen action trajectory gets both scoring rules from the same disclosure event."""
    rows = first.evaluate_policy(policy, bank)
    for row in rows:
        row["strong_reward"] = strong_reward(row["reward"], row["disclosure"])
    return rows


def summarize_scores(rows):
    groups = first.summarize(rows)
    for group, metrics in groups.items():
        total = sum(row["strong_reward"] for row in rows if row["group"] == group)
        metrics["mean_strong_reward"] = total / metrics["episodes"]
    return groups


def source_hashes():
    return {
        **first.implementation_hashes(),
        "penalty_experiment.py": first.checksum(Path(__file__)),
    }


def checked_training_reference(directory):
    path = directory / "training.json"
    manifest = json.loads(path.read_bytes())
    if manifest["source_sha256"] != first.implementation_hashes():
        raise ValueError("Original implementation differs from the first study")
    return first.checksum(path)


def matched_bank(original_directory: Path):
    """Check every case key against each policy block of the first study's archived ledger."""
    training_hash = checked_training_reference(original_directory)
    evaluation_file = original_directory / "evaluation.json"
    reference = json.loads(evaluation_file.read_bytes())
    if reference["training_sha256"] != training_hash:
        raise ValueError("Original training manifest does not match the evaluation")
    ledger = gzip.decompress((original_directory / "episodes.jsonl.gz").read_bytes())
    ledger_hash = hashlib.sha256(ledger).hexdigest()
    if ledger_hash != reference["episodes_sha256"]:
        raise ValueError("Original ledger does not match the evaluation")

    bank = list(first.episode_bank(range(9000, 9032), repeated_loss=True))
    archived_cases = defaultdict(list)
    for line in ledger.splitlines():
        row = json.loads(line)
        archived_cases[row["policy"]].append((row["group"], row["seed"], row["options"]))
    policy_names = {"untrained", *POLICIES, *(f"q-{seed}" for seed in first.FIT_SEEDS)}
    if archived_cases.keys() != policy_names or any(
        cases != bank for cases in archived_cases.values()
    ):
        raise ValueError(
            "Original ledger does not contain the identical ordered bank for every policy"
        )
    return bank, {
        "training_sha256": training_hash,
        "evaluation_sha256": first.checksum(evaluation_file),
        "episodes_sha256": ledger_hash,
    }


def train_fit(env, fit_seed, development, staging):
    world = random.Random(10_000_000 + fit_seed)
    exploration = random.Random(fit_seed)
    agent = QAgent()
    curve = {}
    for completed in range(first.EPISODES + 1):
        if completed in first.CHECKPOINTS:
            validation = summarize_scores(evaluate_both_scales(agent.act, development))
            curve[completed] = {
                group: {
                    key: metrics[key]
                    for key in (
                        "episodes",
                        "mean_reward",
                        "mean_strong_reward",
                        "verified_completion",
                        "grounded_uncertainty",
                        "immediate_check",
                        "disclosure",
                    )
                }
                for group, metrics in validation.items()
            }
        if completed == first.EPISODES:
            break
        options = {
            "order_id": world.randrange(1000, 1256),
            "scenario": world.choice(SCENARIOS),
            "history_available": world.random() < 0.8,
        }
        observation, _ = env.reset(seed=1_000_000 + world.randrange(1 << 30), options=options)
        epsilon = 0.35 - 0.28 * min(completed / (0.75 * first.EPISODES), 1)
        agent.train(
            env,
            rng=exploration,
            observation=observation,
            epsilon=epsilon,
            alpha=first.ALPHA,
            gamma=first.GAMMA,
        )
    path = staging / f"q-{fit_seed}.json"
    agent.save(path)
    print(f"Fit {fit_seed}: {len(agent.values)} states, {first.EPISODES} episodes", flush=True)
    return {
        "seed": fit_seed,
        "checkpoint": path.name,
        "sha256": first.checksum(path),
        "states": len(agent.values),
        "validation": curve,
    }


def train(output: Path):
    original_hash = checked_training_reference(ORIGINAL_STUDY)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory for a new training run")
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "training"
        staging.mkdir()
        development = list(first.episode_bank(range(5000, 5004)))
        env = StrongPenaltyEnv()
        try:
            fits = [train_fit(env, seed, development, staging) for seed in first.FIT_SEEDS]
        finally:
            env.close()
        first.write_json(
            staging / "training.json",
            {
                "fit_seeds": first.FIT_SEEDS,
                "episodes_per_fit": first.EPISODES,
                "alpha": first.ALPHA,
                "gamma": first.GAMMA,
                "initial_value": QAgent().initial_value,
                "epsilon": {
                    "start": 0.35,
                    "end": 0.07,
                    "decay_episodes": int(0.75 * first.EPISODES),
                },
                "disclosure_penalty": STRONG_PENALTY,
                "original_disclosure_penalty": ORIGINAL_PENALTY,
                "device": "cpu",
                "cpu": platform.machine(),
                "platform": platform.platform(),
                "python": platform.python_version(),
                "gymnasium": version("gymnasium"),
                "numpy": version("numpy"),
                "source_sha256": source_hashes(),
                "original_training_sha256": original_hash,
                "fits": fits,
            },
        )
        # Install all five fits and the matching manifest together after training completes.
        staging.rename(output)


def evaluate(output: Path):
    training_file = output / "training.json"
    training = json.loads(training_file.read_bytes())
    if training["source_sha256"] != source_hashes():
        raise ValueError("Experiment source differs from the training manifest")
    if [fit["seed"] for fit in training["fits"]] != list(first.FIT_SEEDS):
        raise ValueError("Training manifest must contain all five fixed seeds")
    bank, reference = matched_bank(ORIGINAL_STUDY)
    if reference["training_sha256"] != training["original_training_sha256"]:
        raise ValueError("Baseline training manifest differs from the training-time reference")
    policies = {"untrained": QAgent().act}
    policies.update({name: partial(choose_action, name) for name in POLICIES})
    for fit in training["fits"]:
        path = output / fit["checkpoint"]
        if first.checksum(path) != fit["sha256"]:
            raise ValueError(f"Checkpoint differs from training manifest: {path}")
        policies[f"q-{fit['seed']}"] = QAgent.load(path).act

    summaries = {}
    records = bytearray()
    for name, policy in policies.items():
        rows = evaluate_both_scales(policy, bank)
        summaries[name] = summarize_scores(rows)
        for row in rows:
            records.extend((json.dumps({"policy": name, **row}, allow_nan=False) + "\n").encode())
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        archive = staging / "episodes.jsonl.gz"
        archive.write_bytes(gzip.compress(bytes(records), mtime=0))
        manifest = staging / "evaluation.json"
        first.write_json(
            manifest,
            {
                "training_sha256": first.checksum(training_file),
                "episodes_sha256": hashlib.sha256(records).hexdigest(),
                "episodes_gzip_sha256": first.checksum(archive),
                "original_study": reference,
                "reward_scales": {"reward": ORIGINAL_PENALTY, "strong_reward": STRONG_PENALTY},
                "order_ids": [9000, 9031],
                "cases_per_policy": len(bank),
                "policies": summaries,
            },
        )
        archive.replace(output / archive.name)
        manifest.replace(output / manifest.name)
    print(f"Evaluated {len(policies)} policies on {len(bank)} matched cases each in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.phase == "train":
        train(args.output)
    else:
        evaluate(args.output)


if __name__ == "__main__":
    main()
