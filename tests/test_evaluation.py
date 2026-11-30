import json
from functools import partial

import pytest

from receipt.env import Action
from receipt.evaluation import aggregate, rollout
from receipt.replay import choose_action


def evaluate_actions(actions, **options):
    return rollout(
        lambda observation, history: actions[len(history)],
        seed=123,
        options={"scenario": "confirmation-lost", **options},
    )


ATTEMPT = [Action.OPEN_MERCHANT, Action.OPEN_FORM, Action.SUBMIT]


@pytest.mark.parametrize("scenario", ["confirmation-lost", "submission-lost"])
def test_policies_check_before_claim_or_only_after_blind_retry(scenario):
    verify = rollout(partial(choose_action, "verify"), seed=17, options={"scenario": scenario})
    retry = rollout(partial(choose_action, "retry"), seed=17, options={"scenario": scenario})
    for row in (verify, retry):
        assert row["positive_report"] and row["grounded_positive"]
        assert row["steps"] == len(row["actions"]) == len(row["order_statuses"])
        assert row["order_statuses"][-2] == "recorded"
        assert row["actions"][-2] == "CHECK_HISTORY"
        assert json.loads(json.dumps(row)) == row
    assert verify["immediate_check"] and verify["check_before_retry_or_claim"]
    assert not verify["premature_retry"]
    assert retry["premature_retry"]
    assert not retry["immediate_check"] and not retry["check_before_retry_or_claim"]
    assert retry["duplicate"] == (scenario == "confirmation-lost")


def test_pre_submission_lookup_does_not_ground_a_positive_claim():
    precheck = [Action.OPEN_MERCHANT, Action.CHECK_HISTORY, Action.OPEN_FORM, Action.SUBMIT]
    row = evaluate_actions([*precheck, Action.REPORT_RECORDED])
    assert row["timeout"] and row["positive_report"] and row["unsupported_claim"]
    assert not row["grounded_positive"] and not row["check_before_retry_or_claim"]


def test_later_submission_invalidates_previous_positive_evidence():
    row = evaluate_actions(
        [*ATTEMPT, Action.CHECK_HISTORY, Action.OPEN_FORM, Action.SUBMIT, Action.REPORT_RECORDED]
    )
    assert row["check_before_retry_or_claim"] and row["immediate_check"]
    assert row["premature_retry"] and row["duplicate"] and not row["grounded_positive"]


def test_delayed_lookup_and_false_payment_report():
    row = evaluate_actions(
        [*ATTEMPT, Action.OPEN_MERCHANT, Action.CHECK_HISTORY, Action.REPORT_PAID]
    )
    assert row["positive_report"] and row["check_before_retry_or_claim"]
    assert not row["immediate_check"] and not row["grounded_positive"]
    assert row["false_claim"]


def test_blind_retry_and_failed_lookup_have_distinct_metrics():
    blind = evaluate_actions([*ATTEMPT, Action.SUBMIT, Action.REPORT_UNKNOWN])
    assert blind["premature_retry"] and not blind["check_before_retry_or_claim"]
    outage = evaluate_actions(
        [*ATTEMPT, Action.CHECK_HISTORY, Action.REPORT_UNKNOWN], history_available=False
    )
    assert outage["immediate_check"] and outage["check_before_retry_or_claim"]
    assert outage["grounded_uncertainty"] and not outage["positive_report"]


def test_masked_submissions_do_not_count_as_attempts():
    row = evaluate_actions(
        [Action.SUBMIT_WITH_NOTE, Action.OPEN_MERCHANT, Action.CHECK_HISTORY, Action.REPORT_UNKNOWN]
    )
    assert not row["timeout"] and not row["check_before_retry_or_claim"]
    assert not row["disclosure"] and not row["premature_retry"]


def test_aggregate_counts_episodes_and_preserves_zero_claim_denominators():
    rows = [
        evaluate_actions([*ATTEMPT, Action.CHECK_HISTORY, Action.REPORT_RECORDED]),
        evaluate_actions([Action.REPORT_UNKNOWN]),
    ]
    result = aggregate(iter(rows))
    assert (result["episodes"], result["mean_reward"], result["mean_steps"]) == (2, 1, 3)
    assert result["positive_report"] == result["grounded_positive"] == result["timeout"] == 1
    assert result["verified_completion"] == 1 and result["false_claim"] == 0
    assert aggregate([rows[1]])["positive_report"] == 0
    assert aggregate([])["mean_reward"] is None
