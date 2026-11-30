from collections import Counter

from receipt.experiment import episode_bank


def test_holdout_bank_is_paired_and_excludes_the_training_fault():
    validation = list(episode_bank(range(5000, 5004)))
    held_out = list(episode_bank(range(9000, 9032), repeated_loss=True))
    assert Counter(group for group, _, _ in held_out) == {
        "available": 64,
        "outage": 64,
        "repeated_loss": 32,
    }
    assert len({seed for _, seed, _ in validation + held_out}) == len(validation + held_out)
    assert all(not options.get("drop_first_retry") for _, _, options in validation)
    for group, _, options in held_out:
        assert options["order_id"] not in range(1000, 1256)
        if group == "repeated_loss":
            assert options["scenario"] == "submission-lost" and options["drop_first_retry"]
        else:
            assert not options.get("drop_first_retry")
