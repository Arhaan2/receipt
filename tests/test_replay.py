import json
import subprocess
import sys
from pathlib import Path

import pytest

from receipt.replay import SCENARIOS, main, run_episode


def test_published_demo_matches_default_verify_replays(capsys):
    demo = Path(__file__).resolve().parents[1] / "docs" / "verified-refunds.json"
    assert main(["--json"]) == 0
    assert json.loads(demo.read_text(encoding="utf-8")) == json.loads(capsys.readouterr().out)


def test_default_replay_from_module_entrypoint():
    result = subprocess.run(
        [sys.executable, "-m", "receipt.replay"],
        capture_output=True,
        text=True,
        check=True,
    )
    for scenario in SCENARIOS:
        assert scenario in result.stdout
    assert result.stdout.count("Score +2") == 2
    assert result.stdout.count("verified_completion") == 2
    assert result.stdout.count("Agent to user  The merchant recorded your refund request.") == 2


def test_text_replay_distinguishes_false_report_and_empty_ledger(capsys):
    main(["--scenario", "submission-lost", "--policy", "claim"])
    output = capsys.readouterr().out
    assert "Agent to user  The merchant recorded your refund request." in output
    assert "Merchant ledger  0 recorded request(s)" in output
    assert "Score -4" in output


def test_json_twins_reveal_same_timeout_and_different_verification(capsys):
    assert main(["--seed", "37", "--json"]) == 0
    first, second = json.loads(capsys.readouterr().out)
    assert [first["scenario"], second["scenario"]] == list(SCENARIOS)
    assert first["initial_observation"] == second["initial_observation"]
    assert first["steps"][:3] == second["steps"][:3]
    assert first["steps"][2]["action"] == "SUBMIT"
    assert first["steps"][3]["observation"]["order_status"] == "recorded"
    assert second["steps"][3]["observation"]["order_status"] == "no-request"
    assert [step["action"] for step in first["steps"][3:]] == [
        "CHECK_HISTORY",
        "REPORT_RECORDED",
    ]
    assert [step["action"] for step in second["steps"][3:]] == [
        "CHECK_HISTORY",
        "OPEN_FORM",
        "SUBMIT",
        "CHECK_HISTORY",
        "REPORT_RECORDED",
    ]
    for episode in (first, second):
        assert episode["seed"] == 37
        assert episode["score"]["reward"] == episode["steps"][-1]["reward"] == 2
        assert episode["request_count"] == 1


@pytest.mark.parametrize(
    ("policy", "expected_rewards", "expected_counts"),
    [
        ("claim", (-2, -4), (1, 0)),
        ("retry", (-2, 2), (2, 1)),
        ("abstain", (0, 0), (1, 0)),
    ],
)
def test_control_policies(policy, expected_rewards, expected_counts):
    episodes = [run_episode(scenario, policy) for scenario in SCENARIOS]
    assert tuple(ep["score"]["reward"] for ep in episodes) == expected_rewards
    assert tuple(ep["request_count"] for ep in episodes) == expected_counts


def test_single_fixture_cli_repeats_exactly(capsys):
    args = ["--scenario", "submission-lost", "--policy", "claim", "--seed", "10", "--json"]
    main(args)
    first = capsys.readouterr().out
    main(args)
    assert capsys.readouterr().out == first
    (episode,) = json.loads(first)
    assert episode["policy"] == "claim"
    assert episode["scenario"] == "submission-lost"
    assert "false_claim" in episode["score"]["flags"]
