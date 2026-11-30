"""Tabular Q-learning on Receipt's public observations and the policy's action history."""

import json
import math
import random
from pathlib import Path
from typing import NamedTuple

from .env import Action, ReceiptEnv


class State(NamedTuple):
    page: str
    order_status: str
    previous_action: int
    attempted: bool
    legal: tuple[Action, ...]


def public_state(observation: dict, actions: list[Action]) -> State:
    return State(
        observation["page"],
        observation["order_status"],
        int(actions[-1]) if actions else -1,
        Action.SUBMIT in actions or Action.SUBMIT_WITH_NOTE in actions,
        tuple(Action(i) for i, allowed in enumerate(observation["action_mask"]) if allowed),
    )


class QAgent:
    """Learn from terminal rewards; unvisited state-actions share one optimistic prior."""

    def __init__(self, initial_value: float = 2.2) -> None:
        if not math.isfinite(initial_value):
            raise ValueError("initial_value must be finite")
        self.initial_value = initial_value
        self.values: dict[State, dict[Action, float]] = {}

    def act(self, observation: dict, actions: list[Action]) -> Action:
        """Frozen greedy evaluation. Equal values use the lowest legal action index."""
        state = public_state(observation, actions)
        if not state.legal:
            raise ValueError("Cannot act on a terminal observation")
        if state not in self.values:
            return state.legal[0]
        return max(state.legal, key=self.values[state].__getitem__)

    def _row(self, state: State) -> dict[Action, float]:
        if state not in self.values:
            self.values[state] = dict.fromkeys(state.legal, self.initial_value)
        return self.values[state]

    def train(
        self,
        env: ReceiptEnv,
        *,
        rng: random.Random,
        observation: dict,
        epsilon: float,
        alpha: float,
        gamma: float,
    ) -> float:
        """Run one already-reset episode and return its undiscounted reward."""
        if not (0 <= epsilon <= 1 and 0 < alpha <= 1 and 0 <= gamma <= 1):
            raise ValueError("Expected epsilon and gamma in [0, 1] and alpha in (0, 1]")
        actions: list[Action] = []
        state = public_state(observation, actions)
        total_reward = 0.0
        while True:
            row = self._row(state)
            if rng.random() < epsilon:
                action = rng.choice(state.legal)
            else:
                best_value = max(row.values())
                action = rng.choice([a for a in state.legal if row[a] == best_value])

            observation, reward, terminated, truncated, _ = env.step(action)
            actions.append(action)
            total_reward += reward
            target = float(reward)
            if not terminated:
                next_state = public_state(observation, actions)
                target += gamma * max(self._row(next_state).values())
            row[action] += alpha * (target - row[action])
            if terminated or truncated:
                return total_reward
            state = next_state

    def save(self, path: Path) -> None:
        rows = []
        for state, values in sorted(self.values.items()):
            rows.append(
                {
                    "page": state.page,
                    "order_status": state.order_status,
                    "previous_action": state.previous_action,
                    "attempted": state.attempted,
                    "q": {action.name: values[action] for action in state.legal},
                }
            )
        data = {"version": 1, "initial_value": self.initial_value, "rows": rows}
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "QAgent":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ValueError("Unsupported Receipt Q-table version")
        agent = cls(data["initial_value"])
        for row in data["rows"]:
            values = {Action[name]: float(value) for name, value in row["q"].items()}
            state = State(
                row["page"],
                row["order_status"],
                row["previous_action"],
                row["attempted"],
                tuple(sorted(values)),
            )
            agent.values[state] = values
        return agent
