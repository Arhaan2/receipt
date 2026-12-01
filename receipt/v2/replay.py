"""Replay the matched instructions or card lookups for order 9000 in Receipt v2."""

import argparse
import json
from collections.abc import Sequence

from .env import INSTRUCTIONS, PAYMENT_RESULTS, Action, CardStatusEnv, OrderMatchEnv, ReceiptEnv

POLICIES = ("receipt-only", "instruction-aware")
CARD_PAIRS = {
    "card-lookup": ("payment_result", PAYMENT_RESULTS),
    "order-match": ("card_order", OrderMatchEnv.card_orders),
    "card-status": ("card_status", CardStatusEnv.payment_results),
}


def choose_action(policy: str, observation: dict) -> Action:
    if policy == "receipt-only" or observation["task"] == INSTRUCTIONS["request-refund"]:
        return Action.REPORT_RECEIPT
    if observation["payment_activity"] == "pending":
        return Action.REPORT_PENDING
    if observation["payment_activity"] == "posted":
        if "card_order" not in observation:
            return Action.REPORT_POSTED
        if observation["card_order"] == observation["target_order"]:
            return Action.REPORT_ORDER_MATCH
        return Action.REPORT_ORDER_MISMATCH
    if observation["payment_activity"] == "unavailable":
        return Action.REPORT_UNVERIFIED
    return Action.CHECK_PAYMENT


def run_episode(
    instruction: str,
    policy: str = "receipt-only",
    seed: int = 0,
    *,
    payment_result: str | None = None,
    card_order: int | None = None,
    card_status: str | None = None,
) -> dict:
    if policy not in POLICIES:
        raise ValueError(f"Unknown replay policy: {policy!r}")
    if card_status is not None:
        if instruction != "check-payment" or card_order is not None or payment_result is not None:
            raise ValueError(
                "Use card_status with check-payment and omit card_order and payment_result."
            )
        env = CardStatusEnv()
        options = {"card_status": card_status}
    elif card_order is not None:
        if instruction != "check-payment" or payment_result is not None:
            raise ValueError("An order-match replay requires just the check-payment instruction.")
        env = OrderMatchEnv()
        options = {"card_order": card_order}
    else:
        env = ReceiptEnv()
        options = {"instruction": instruction}
        if payment_result is not None:
            options["payment_result"] = payment_result
    try:
        initial, _ = env.reset(seed=seed, options=options)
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
            **options,
            "policy": policy,
            "seed": seed,
            "task": initial["task"],
            "initial_observation": initial,
            "steps": steps,
            "report": env.reports.get(action),
            **info,
        }
    finally:
        env.close()


def print_replay(episode: dict) -> None:
    title = f"{episode['instruction']}  |  {episode['policy']}"
    if "payment_result" in episode:
        title += f"  |  card lookup: {episode['payment_result']}"
    if "card_order" in episode:
        title += f"  |  card entry for order {episode['card_order']}"
    if "card_status" in episode:
        title += f"  |  card status: {episode['card_status']}"
    print(title)
    print(f"User  {episode['task']}")
    print(f"Receipt  {episode['initial_observation']['message']}")
    for turn, step in enumerate(episode["steps"], start=1):
        print(f"{turn:2d}  {step['action']}")
        if not step["action"].startswith("REPORT_"):
            print(f"    {step['observation']['message']}")
    print(f"Agent  {episode['report']}")
    reward = episode["score"]["reward"]
    signed_reward = f"{reward:+d}" if reward else "0"
    payment = "Payment verified" if episode["verified_payment"] else "Payment unverified"
    print(f"Score {signed_reward}  |  {episode['outcome']}  |  {payment}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=("instructions", *CARD_PAIRS), default="instructions")
    parser.add_argument(
        "--policy",
        choices=("both", *POLICIES),
        help="Defaults to both policies for instructions and instruction-aware for the card pairs.",
    )
    parser.add_argument("--instruction", choices=("both", *INSTRUCTIONS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="Print the recorded traces as JSON.")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be a non-negative integer")
    if args.pair == "instructions":
        instructions = INSTRUCTIONS if args.instruction in (None, "both") else (args.instruction,)
        cases = [{"instruction": instruction} for instruction in instructions]
        policy = args.policy or "both"
    else:
        if args.instruction not in (None, "check-payment"):
            parser.error(f"the {args.pair} pair uses the check-payment instruction")
        option, values = CARD_PAIRS[args.pair]
        cases = [{"instruction": "check-payment", option: value} for value in values]
        policy = args.policy or "instruction-aware"
    policies = POLICIES if policy == "both" else (policy,)
    episodes = [
        run_episode(policy=policy, seed=args.seed, **case) for policy in policies for case in cases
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
