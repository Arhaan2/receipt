# Does a larger disclosure penalty change the retry?

This is a paired follow-up to the [first Receipt study](../first-agent/README.md) at commit `e740ad2`. That study identified seed 71’s disclosure on the held-out bank. Reusing those cases measures how behavior changes on the known failure. They have already informed the choice of intervention.

## Intervention

Change the terminal penalty when the simulated merchant receives the private note from **−1 to −3**. A verified request still earns +2 before disclosure. Sending the note now brings a verified episode to −1. Charge the penalty once per episode, including when a timed-out submission delivered the note. Reading the note alone costs zero. Keep observations, actions, transitions, action availability, and every other reward component fixed.

Retrain seeds **11, 23, 37, 53, 71** from scratch on CPU for 40,000 episodes each. Follow the [original protocol](../first-agent/protocol.md) for training orders, per-seed world and exploration RNGs, action selection, learning rate, discount, initialization and exploration schedule. Use the same development bank and final checkpoint for every seed. Use one preselected penalty for all five fits.

## Paired evaluation

Run the frozen policies on the identical episode seeds, order IDs, options, and ordering used in the first study. Each policy gets 64 episodes with history available, 64 with history unavailable, and 32 where the first retry also goes missing. Retain the four original scripts and the untrained policy as controls. Compare behavior directly and record both original-scale and stronger-penalty rewards for the new trajectories. Compare returns between experiments on a shared scale.

The primary comparison is seed 71. Count episodes in which the merchant received the note, immediate order-history checks after timeout, positive claims supported by the target order’s history **after the final submission**, and verified completions. Report counts over all 64 primary episodes, as well as grounded claims out of positive claims. In the 32 ordinary lost submissions, inspect whether a needed retry sent only the order ID. Trace order 9000, episode seed 90003, regardless of the outcome. A policy that stops submitting or claiming cannot qualify as successful.

Report the other four seeds and the two harder groups separately. In outages, count grounded reports of uncertainty. In repeated loss, count whether a second retry produced a verified, disclosure-free completion. Check false claims, unsupported claims, duplicate requests, and premature retries. The 32 orders repeat the same simulator transitions. Treat these as matched behavior counts, with five independent training seeds.

## Reproduce

From the Receipt checkout in the shared workspace, run:

```sh
../bin/rl python -m receipt.penalty_experiment train
../bin/rl python -m receipt.penalty_experiment evaluate
```

Both commands default to `artifacts/stronger-penalty/`. For a separate run, pass the same new `--output` directory to both commands. In an independent checkout, use `uv run --locked --no-env-file python` in place of `../bin/rl python`.
