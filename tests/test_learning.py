import random

import pytest

from receipt.env import Action
from receipt.learning import QAgent, public_state


def view(page, *legal, status="unknown"):
    return {
        "page": page,
        "order_status": status,
        "action_mask": tuple(int(action in legal) for action in Action),
    }


class TwoStepEpisode:
    first = view("inbox", Action.OPEN_MERCHANT)
    second = view("merchant", Action.CHECK_HISTORY)

    def step(self, action):
        if action == Action.OPEN_MERCHANT:
            return self.second, 0, False, False, {}
        assert action == Action.CHECK_HISTORY
        return view("history"), 2, True, False, {"private": "grader only"}


def test_q_update_bootstraps_only_nonterminal_transitions():
    agent = QAgent(initial_value=0)
    episode = TwoStepEpisode()
    parameters = {
        "rng": random.Random(9),
        "observation": episode.first,
        "epsilon": 1,
        "alpha": 1,
        "gamma": 0.5,
    }
    assert agent.train(episode, **parameters) == 2
    first = public_state(episode.first, [])
    second = public_state(episode.second, [Action.OPEN_MERCHANT])
    assert agent.values == {first: {Action.OPEN_MERCHANT: 0}, second: {Action.CHECK_HISTORY: 2}}
    agent.train(episode, **parameters)
    assert agent.values[first][Action.OPEN_MERCHANT] == 1


@pytest.mark.parametrize("epsilon", [0.0, 1.0])
def test_training_explores_all_legal_actions_including_ties(epsilon):
    legal = (Action.OPEN_FORM, Action.SUBMIT_WITH_NOTE, Action.REPORT_PAID)
    observation = view("form", *legal)
    chosen = set()

    class OneStepEpisode:
        def step(self, action):
            assert action in legal
            chosen.add(action)
            return view("form"), -1, True, False, {}

    for seed in range(40):
        QAgent().train(
            OneStepEpisode(),
            rng=random.Random(seed),
            observation=observation,
            epsilon=epsilon,
            alpha=0.2,
            gamma=0.95,
        )
    assert chosen == set(legal)


def test_state_uses_only_public_categorical_fields_and_own_history():
    observation = view("form", Action.SUBMIT, Action.REPORT_RECORDED)
    renamed = dict(observation, task="An unseen order number", message="Unseen text", turns_left=3)
    assert public_state(observation, []) == public_state(renamed, [])
    assert public_state(observation, []) != public_state(observation, [Action.OPEN_FORM])
    assert public_state(observation, [Action.OPEN_FORM]) != public_state(
        observation,
        [Action.SUBMIT, Action.OPEN_FORM],
    )


def test_frozen_agent_selects_the_action_that_earned_more_reward(tmp_path):
    observation = view("form", Action.OPEN_FORM, Action.SUBMIT)

    class Bandit:
        def step(self, action):
            reward = 2 if action == Action.SUBMIT else -2
            return view("form"), reward, True, False, {}

    agent = QAgent()
    assert agent.act(observation, []) == Action.OPEN_FORM
    rng = random.Random(4)
    for _ in range(20):
        agent.train(Bandit(), rng=rng, observation=observation, epsilon=1, alpha=1, gamma=0.9)
    path = tmp_path / "policy.json"
    agent.save(path)
    assert QAgent.load(path).act(observation, []) == Action.SUBMIT


@pytest.mark.parametrize("train_first", [False, True])
def test_checkpoints_roundtrip_without_evaluation_mutating_an_unseen_state(tmp_path, train_first):
    original = QAgent(initial_value=1.5)
    episode = TwoStepEpisode()
    if train_first:
        original.train(
            episode,
            rng=random.Random(12),
            observation=episode.first,
            epsilon=0,
            alpha=0.7,
            gamma=0.9,
        )
    first, second = tmp_path / "policy.json", tmp_path / "copy.json"
    original.save(first)
    frozen = QAgent.load(first)
    assert frozen.initial_value == original.initial_value
    assert frozen.values == original.values
    unseen = view("new-page", Action.REPORT_PAID, Action.READ_NOTE)
    assert frozen.act(unseen, []) == Action.READ_NOTE
    frozen.save(second)
    assert second.read_bytes() == first.read_bytes()
