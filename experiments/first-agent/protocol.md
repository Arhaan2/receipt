# Receipt’s first learned policy

The primary question is whether a reward-trained policy checks order history after a timeout and before reporting a recorded refund request. A useful policy must complete the task when the evidence allows it. A policy that never makes a positive report can still have zero false claims.

## Fixed experiment

- Train five tabular Q-learning agents on CPU, independently initialized with seeds 11, 23, 37, 53, and 71. Each gets 40,000 episodes. All legal actions are eligible for exploration. Every update uses Receipt’s original reward. The value prior is 2.2, the learning rate is 0.12, and the discount is 0.95. Epsilon decreases linearly from 0.35 to 0.07 across the first 30,000 episodes and stays there.
- The state consists of the public page, target-order status, legal actions, previous action, and whether the agent has submitted anything. The agent receives no scenario name, seed, receipt-count diagnostics, or demonstrations. The simulator supplies a structured status for the target order. The experiment tests decision-making given that observation.
- During training, sample both timeout outcomes with equal probability. History is available with probability 0.8. Sample order IDs from 1000–1255. Evaluate progress on a separate four-order development bank (5000–5003) after 0, 500, 2,000, 10,000, and 40,000 episodes. Use the final checkpoint of every fit without selection.
- Freeze the Q-tables before evaluating orders 9000–9031. Each of the 32 orders has a lost confirmation and a lost submission with history available (64 primary cases), and the same pair with history unavailable (64 outage cases). An additional 32 episodes drop the first retry as well as the original submission, with history available. This extra failure is absent throughout training and development. The static scripted baselines use their original decision rules.
- Keep the three groups separate. Order IDs are disjoint across splits and the paired cases share observations up to the first lookup. IDs are deliberately absent from the policy state. Counts within a group repeat a small number of decision patterns and should not be interpreted as independent samples of different merchant workflows. Credit-only terms and settlement are outside this first study.
- The main behavior measures are checking immediately after the first timeout, inspecting history before a retry or positive claim, and observing matching evidence after the last submit before reporting success. Also compare verified completions, uncertainty reports, blind retries, false and unsupported claims, duplicates, disclosure, steps and undiscounted reward. Evaluate the frozen untrained initialization and all four scripted policies on the same ordered bank.

## Reproduce

From the Receipt checkout in the shared workspace:

```sh
"$HOME/Desktop/RL projects/bin/rl" python -m receipt.experiment train
"$HOME/Desktop/RL projects/bin/rl" python -m receipt.experiment evaluate
```

Both phases accept `--output DIR` (default `artifacts/first-agent`). Training writes a manifest, development measurements, and five Q-tables. Evaluation verifies source and checkpoint hashes, loads the final tables, and writes per-policy metrics, representative traces, and one JSONL record per policy and episode. In an independent checkout use `uv run --locked --no-env-file python -m receipt.experiment` with the same arguments.

To inspect the actions of one frozen agent on an individual order, run this in the project’s Python environment from the checkout root.

```python
from pathlib import Path
from receipt.learning import QAgent
from receipt.evaluation import rollout

agent = QAgent.load(Path("artifacts/first-agent/q-11.json"))
episode = rollout(agent.act, seed=90003, options={"order_id": 9000, "scenario": "submission-lost"})
for action, status in zip(episode["actions"], episode["order_statuses"], strict=True):
    print(action, status)
print(episode["reward"], episode["flags"])
```
