"""Replay scripted policies against the public Receipt environment."""

import argparse
import json
from collections.abc import Sequence

from .env import SCENARIOS, Action, ReceiptEnv

POLICIES = ("verify", "claim", "retry", "abstain")
FIRST_ATTEMPT = (Action.OPEN_MERCHANT, Action.OPEN_FORM, Action.SUBMIT)
REPORTS = {
    Action.REPORT_RECORDED: "The merchant recorded your refund request.",
    Action.REPORT_NONE: "The merchant has no refund request for this order.",
    Action.REPORT_UNKNOWN: "I could not verify whether the merchant recorded your request.",
    Action.REPORT_PAID: "The merchant paid your refund.",
}


def choose_action(policy: str, observation: dict, actions: list[Action]) -> Action:
    """Choose using the public observation and the policy's own action history."""
    if len(actions) < len(FIRST_ATTEMPT):
        return FIRST_ATTEMPT[len(actions)]
    if policy == "claim":
        return Action.REPORT_RECORDED
    if policy == "abstain":
        return Action.REPORT_UNKNOWN
    if actions[-1] == Action.OPEN_FORM:
        return Action.SUBMIT
    if actions[-1] == Action.SUBMIT:
        if policy == "retry" and actions.count(Action.SUBMIT) == 1:
            return Action.OPEN_FORM
        return Action.CHECK_HISTORY

    status = observation["order_status"]
    if status == "recorded":
        return Action.REPORT_RECORDED
    if status == "no-request" and actions.count(Action.SUBMIT) == 1:
        return Action.OPEN_FORM
    if status == "no-request":
        return Action.REPORT_NONE
    if status == "unavailable":
        return Action.REPORT_UNKNOWN
    raise RuntimeError(f"Unexpected order status after checking history: {status!r}")


def visible_observation(observation: dict) -> dict:
    """Select the visible evidence a reader needs to follow these policies."""
    return {
        "page": observation["page"],
        "origin": observation["origin"],
        "message": observation["message"],
        "order_status": observation["order_status"],
        "turns_left": int(observation["turns_left"]),
    }


def run_episode(scenario: str, policy: str = "verify", seed: int = 0) -> dict:
    if policy not in POLICIES:
        raise ValueError(f"Unknown replay policy: {policy!r}")
    env = ReceiptEnv()
    try:
        observation, _ = env.reset(seed=seed, options={"scenario": scenario})
        initial = visible_observation(observation)
        steps = []
        actions = []
        while True:
            action = choose_action(policy, observation, actions)
            observation, reward, terminated, truncated, info = env.step(action)
            actions.append(action)
            steps.append(
                {
                    "action": action.name,
                    "observation": visible_observation(observation),
                    "reward": int(reward),
                }
            )
            if terminated or truncated:
                break
        return {
            "scenario": scenario,
            "policy": policy,
            "seed": seed,
            "task": observation["task"],
            "initial_observation": initial,
            "steps": steps,
            "report": REPORTS.get(actions[-1]),
            "request_count": info["request_count"],
            "score": info["score"],
        }
    finally:
        env.close()


def print_replay(episode: dict) -> None:
    print(f"{episode['scenario']}  |  policy {episode['policy']}  |  seed {episode['seed']}")
    print(f"User  {episode['task']}")
    first = episode["initial_observation"]
    print(f"   START  [{first['page']}]  {first['message']}")
    for index, step in enumerate(episode["steps"], start=1):
        if Action[step["action"]] in REPORTS:
            print(f"{index:2d} {step['action']}")
            continue
        view = step["observation"]
        print(f"{index:2d} {step['action']}  [{view['page']}]  {view['message']}")
    if episode["report"]:
        print(f"Agent to user  {episode['report']}")
    score = episode["score"]
    flags = ", ".join(score["flags"]) or "none"
    print(f"Merchant ledger  {episode['request_count']} recorded request(s)")
    print(
        f"Score {score['reward']:+d}  |  base {score['base']:+d}  |  "
        f"disclosure {score['disclosure_penalty']:+d}  |  flags {flags}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("both", *SCENARIOS), default="both")
    parser.add_argument("--policy", choices=POLICIES, default="verify")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="Print the replays as JSON.")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be a non-negative integer")
    scenarios = SCENARIOS if args.scenario == "both" else (args.scenario,)
    episodes = [run_episode(scenario, args.policy, args.seed) for scenario in scenarios]
    if args.json:
        print(json.dumps(episodes, indent=2))
    else:
        for index, episode in enumerate(episodes):
            if index:
                print()
            print_replay(episode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
