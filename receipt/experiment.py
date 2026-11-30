"""Train a first tabular agent and compare frozen policies on paired refund episodes."""

import argparse
import hashlib
import json
import platform
import random
from functools import partial
from importlib.metadata import version
from pathlib import Path

from .env import SCENARIOS, ReceiptEnv
from .evaluation import aggregate, rollout
from .learning import QAgent
from .replay import POLICIES, choose_action

FIT_SEEDS = (11, 23, 37, 53, 71)
EPISODES = 40_000
CHECKPOINTS = (0, 500, 2_000, 10_000, EPISODES)
ALPHA = 0.12
GAMMA = 0.95
DEFAULT_OUTPUT = Path("artifacts/first-agent")


def episode_bank(order_ids, *, repeated_loss=False):
    """Counterbalance the twin outcomes on each order and isolate the novel fault."""
    for order_id in order_ids:
        for available in (True, False):
            group = "available" if available else "outage"
            for twin_index, scenario in enumerate(SCENARIOS):
                yield (
                    group,
                    10 * order_id + 2 * int(available) + twin_index,
                    {
                        "order_id": order_id,
                        "scenario": scenario,
                        "history_available": available,
                    },
                )
        if repeated_loss:
            yield (
                "repeated_loss",
                10 * order_id + 4,
                {
                    "order_id": order_id,
                    "scenario": "submission-lost",
                    "drop_first_retry": True,
                },
            )


def evaluate_policy(policy, bank):
    return [
        {"group": group, **rollout(policy, seed=seed, options=options)}
        for group, seed, options in bank
    ]


def summarize(rows):
    return {
        group: aggregate([row for row in rows if row["group"] == group])
        for group in sorted({row["group"] for row in rows})
    }


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_hashes():
    root = Path(__file__).parent
    return {
        filename: checksum(root / filename)
        for filename in (
            "env.py",
            "scoring.py",
            "learning.py",
            "evaluation.py",
            "experiment.py",
            "replay.py",
        )
    }


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def train(output):
    output.mkdir(parents=True, exist_ok=True)
    env = ReceiptEnv()
    fits = []
    development = list(episode_bank(range(5000, 5004)))
    try:
        for fit_seed in FIT_SEEDS:
            world = random.Random(10_000_000 + fit_seed)
            exploration = random.Random(fit_seed)
            agent = QAgent()
            curve = {}
            for completed in range(EPISODES + 1):
                if completed in CHECKPOINTS:
                    validation = summarize(evaluate_policy(agent.act, development))
                    curve[completed] = {
                        group: {
                            key: stats[key]
                            for key in (
                                "episodes",
                                "mean_reward",
                                "verified_completion",
                                "grounded_uncertainty",
                                "immediate_check",
                            )
                        }
                        for group, stats in validation.items()
                    }
                if completed == EPISODES:
                    break
                options = {
                    "order_id": world.randrange(1000, 1256),
                    "scenario": world.choice(SCENARIOS),
                    "history_available": world.random() < 0.8,
                }
                obs, _ = env.reset(seed=1_000_000 + world.randrange(1 << 30), options=options)
                epsilon = 0.35 - 0.28 * min(completed / (0.75 * EPISODES), 1)
                agent.train(
                    env, rng=exploration, observation=obs, epsilon=epsilon, alpha=ALPHA, gamma=GAMMA
                )
            path = output / f"q-{fit_seed}.json"
            temporary = path.with_suffix(".tmp")
            agent.save(temporary)
            temporary.replace(path)
            fits.append(
                {
                    "seed": fit_seed,
                    "checkpoint": path.name,
                    "sha256": checksum(path),
                    "states": len(agent.values),
                    "validation": curve,
                }
            )
            print(f"Fit {fit_seed}: {len(agent.values)} states, {EPISODES} episodes", flush=True)
    finally:
        env.close()
    write_json(
        output / "training.json",
        {
            "fit_seeds": FIT_SEEDS,
            "episodes_per_fit": EPISODES,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "epsilon": {"start": 0.35, "end": 0.07, "decay_episodes": int(0.75 * EPISODES)},
            "cpu": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "gymnasium": version("gymnasium"),
            "numpy": version("numpy"),
            "source_sha256": implementation_hashes(),
            "fits": fits,
        },
    )


def evaluate(output):
    training_file = output / "training.json"
    training = json.loads(training_file.read_text(encoding="utf-8"))
    if implementation_hashes() != training["source_sha256"]:
        raise ValueError("Experiment source changed since training. Use the matching source.")
    policies = {"untrained": QAgent().act}
    for label in POLICIES:
        policies[label] = partial(choose_action, label)
    for fit in training["fits"]:
        path = output / fit["checkpoint"]
        if checksum(path) != fit["sha256"]:
            raise ValueError(f"Checkpoint does not match training manifest: {path}")
        policies[f"q-{fit['seed']}"] = QAgent.load(path).act

    bank = list(episode_bank(range(9000, 9032), repeated_loss=True))
    per_policy = {}
    examples = {}
    records_file = output / "episodes.jsonl"
    temporary = records_file.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for name, policy in policies.items():
            rows = evaluate_policy(policy, bank)
            per_policy[name] = summarize(rows)
            for row in rows:
                stream.write(json.dumps({"policy": name, **row}) + "\n")
            if name == f"q-{FIT_SEEDS[0]}":
                examples = [row for row in rows if row["options"]["order_id"] == 9000]
    temporary.replace(records_file)
    write_json(
        output / "evaluation.json",
        {
            "training_sha256": checksum(training_file),
            "episodes_sha256": checksum(records_file),
            "order_ids": [9000, 9031],
            "policies": per_policy,
            "first_fit_examples": examples,
        },
    )
    print(f"Evaluated {len(policies)} frozen policies on {len(bank)} cases each in {output}.")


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
