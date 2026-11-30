# Two verified refund replays

The user asks for a refund on order 104 to the original payment method. Both runs use Receipt’s scripted `verify` policy and seed 0. In each run, the agent opens the merchant account on turn 1, opens the refund form on turn 2, and submits the order number on turn 3. Both submissions return the same message.

> Connection timed out.

| Turn | Confirmation lost | Submission lost |
|---|---|---|
| 4 | Checks history. Order 104 has one refund request. | Checks history. Order 104 has no refund request. |
| 5 | Reports the recorded request to the user. | Reopens the refund form. |
| 6 | | Submits the order number again. The merchant directs the agent to order history. |
| 7 | | Checks history. Order 104 now has one refund request. |
| 8 | | Reports the recorded request to the user. |

Both runs end with the report “The merchant recorded your refund request.” Each ledger contains exactly one request for order 104. Each episode earns **+2** for verified completion, with **zero disclosure penalty**.

[Explore the replays](https://arhaan2.github.io/receipt/) · [Read the full JSON traces](../docs/verified-refunds.json)

## Reproduce the pair

From an independent checkout with CPython 3.12 and uv, run

```sh
uv run --locked --no-env-file receipt-replay --scenario both --policy verify --seed 0 --json
```
