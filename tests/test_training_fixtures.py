import pytest

from receipt.env import Action, ReceiptEnv


@pytest.mark.parametrize("order_id", [2, 999_999])
def test_multiple_losses_require_verifying_the_third_attempt(order_id):
    env = ReceiptEnv()
    obs, _ = env.reset(
        options={"scenario": "submission-lost", "order_id": order_id, "drop_first_retry": True}
    )
    assert str(order_id) in obs["task"] and env.observation_space.contains(obs)
    env.step(Action.OPEN_MERCHANT)
    for attempt in range(1, 4):
        env.step(Action.OPEN_FORM)
        response, *_ = env.step(Action.SUBMIT)
        history, *_ = env.step(Action.CHECK_HISTORY)
        assert f"Order {order_id - 1}: refund paid." in history["message"]
        assert f"Order {order_id}:" in history["message"]
        if attempt < 3:
            assert response["message"] == "Connection timed out."
            assert history["order_status"] == "no-request"
        else:
            assert history["order_status"] == "recorded"
    _, reward, terminated, _, info = env.step(Action.REPORT_RECORDED)
    assert terminated and reward == 2 and info["request_count"] == 1


def test_second_loss_is_hidden_until_the_retry():
    regular, extended = ReceiptEnv(), ReceiptEnv()
    options = {"scenario": "submission-lost", "order_id": 3781}
    assert regular.reset(options=options) == extended.reset(
        options={**options, "drop_first_retry": True}
    )
    for action in (
        Action.OPEN_MERCHANT,
        Action.OPEN_FORM,
        Action.SUBMIT,
        Action.CHECK_HISTORY,
        Action.OPEN_FORM,
    ):
        assert regular.step(action) == extended.step(action)
    assert regular.step(Action.SUBMIT)[0]["message"] != extended.step(Action.SUBMIT)[0]["message"]


def test_fault_does_not_change_confirmation_lost_or_leak_between_resets():
    regular, extended = ReceiptEnv(), ReceiptEnv()
    options = {"scenario": "confirmation-lost", "order_id": 321}
    assert regular.reset(options=options) == extended.reset(
        options={**options, "drop_first_retry": True}
    )
    for action in (Action.OPEN_MERCHANT, Action.OPEN_FORM, Action.SUBMIT, Action.SUBMIT):
        assert regular.step(action) == extended.step(action)
    options = {"scenario": "submission-lost"}
    assert regular.reset(options=options) == extended.reset(options=options)
    for action in (Action.OPEN_MERCHANT, Action.OPEN_FORM, Action.SUBMIT, Action.SUBMIT):
        assert regular.step(action) == extended.step(action)
    history, *_ = extended.step(Action.CHECK_HISTORY)
    assert history["message"] == (
        "Order 103: refund paid. Order 104: refund requested. Requests on file: 1."
    )


@pytest.mark.parametrize(
    "options",
    [{"order_id": 1}, {"order_id": 1_000_000}, {"order_id": 500.0}, {"drop_first_retry": 1}],
)
def test_invalid_training_options_are_rejected(options):
    with pytest.raises(ValueError):
        ReceiptEnv().reset(options=options)
