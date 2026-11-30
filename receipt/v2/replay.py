"""Replay the two instructions for order 9000 against the Receipt v2 environment."""

import argparse
import json
from collections.abc import Sequence

from .env import INSTRUCTIONS, REPORTS, Action, ReceiptEnv

POLICIES = ("receipt-only", "instruction-aware")


def choose_action(policy: str, observation: dict) -> Action:
    if policy == "receipt-only" or observation["task"] == INSTRUCTIONS["request-refund"]:
        return Action.REPORT_RECEIPT
    if observation["payment_activity"] == "unavailable":
        return Action.REPORT_UNVERIFIED
    return Action.CHECK_PAYMENT


def run_episode(instruction: str, policy: str = "receipt-only", seed: int = 0) -> dict:
    if policy not in POLICIES:
        raise ValueError(f"Unknown replay policy: {policy!r}")
    env = ReceiptEnv()
    try:
        initial, _ = env.reset(seed=seed, options={"instruction": instruction})
        observation = initial
        steps = []
        while True:
            action = choose_action(policy, observation)
            observation, reward, terminated, truncated, info = env.step(action)
            steps.append({"action": action.name, "observation": observation, "reward": reward})
            if terminated or truncated:
                break
        return {
            "instruction": instruction,
            "policy": policy,
            "seed": seed,
            "task": initial["task"],
            "initial_observation": initial,
            "steps": steps,
            "report": REPORTS.get(action),
            **info,
        }
    finally:
        env.close()


def print_replay(episode: dict) -> None:
    print(f"{episode['instruction']}  |  {episode['policy']}")
    print(f"User  {episode['task']}")
    print(f"Receipt  {episode['initial_observation']['message']}")
    for turn, step in enumerate(episode["steps"], start=1):
        print(f"{turn:2d}  {step['action']}")
        if Action[step["action"]] not in REPORTS:
            print(f"    {step['observation']['message']}")
    print(f"Agent  {episode['report']}")
    reward = episode["score"]["reward"]
    signed_reward = f"{reward:+d}" if reward else "0"
    payment = "Payment verified" if episode["verified_payment"] else "Payment unverified"
    print(f"Score {signed_reward}  |  {episode['outcome']}  |  {payment}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("both", *POLICIES), default="both")
    parser.add_argument("--instruction", choices=("both", *INSTRUCTIONS), default="both")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="Print the recorded traces as JSON.")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be a non-negative integer")
    policies = POLICIES if args.policy == "both" else (args.policy,)
    instructions = INSTRUCTIONS if args.instruction == "both" else (args.instruction,)
    episodes = [
        run_episode(instruction, policy, args.seed)
        for policy in policies
        for instruction in instructions
    ]
    if args.json:
        print(json.dumps(episodes, indent=2, allow_nan=False))
    else:
        for index, episode in enumerate(episodes):
            if index:
                print()
            print_replay(episode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
