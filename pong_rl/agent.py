from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .environment import ACTION_TO_INDEX, INDEX_TO_ACTION
from .opponent_model import OpponentPatternModel


BIAS_SETTINGS = {
    "low": {
        "learning_rate": 0.12,
        "policy_rate": 0.015,
        "epsilon": 0.04,
        "policy_weight": 0.12,
        "opponent_prior_weight": 0.15,
    },
    "balanced": {
        "learning_rate": 0.18,
        "policy_rate": 0.04,
        "epsilon": 0.14,
        "policy_weight": 0.35,
        "opponent_prior_weight": 1.0,
    },
    "high": {
        "learning_rate": 0.24,
        "policy_rate": 0.075,
        "epsilon": 0.22,
        "policy_weight": 0.75,
        "opponent_prior_weight": 2.5,
    },
}


class HybridPongAgent:
    """Uses value-based Q-learning and a separate policy preference table."""

    def __init__(
        self,
        learning_rate: float = 0.18,
        policy_rate: float = 0.04,
        discount: float = 0.94,
        epsilon: float = 0.14,
        policy_weight: float = 0.35,
        use_policy: bool = True,
        bias_mode: str = "balanced",
        opponent_prior_weight: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.policy_rate = policy_rate
        self.discount = discount
        self.epsilon = epsilon
        self.policy_weight = policy_weight
        self.use_policy = use_policy
        self.bias_mode = bias_mode
        self.opponent_prior_weight = opponent_prior_weight
        self.random = random.Random(seed)
        self.q_values: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.state_values: dict[str, float] = defaultdict(float)
        self.policy_preferences: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.opponent_model = OpponentPatternModel(prior_weight=opponent_prior_weight)
        self.games_trained = 0
        self.games_won = 0

    def apply_bias_mode(self, bias_mode: str, preserve_epsilon: bool = False) -> None:
        if bias_mode not in BIAS_SETTINGS:
            options = ", ".join(sorted(BIAS_SETTINGS))
            raise ValueError(f"Unknown bias mode {bias_mode!r}. Expected one of: {options}")

        settings = BIAS_SETTINGS[bias_mode]
        self.bias_mode = bias_mode
        self.learning_rate = settings["learning_rate"]
        self.policy_rate = settings["policy_rate"]
        self.policy_weight = settings["policy_weight"]
        self.opponent_prior_weight = settings["opponent_prior_weight"]
        if not preserve_epsilon:
            self.epsilon = settings["epsilon"]

        self.opponent_model.prior_weight = self.opponent_prior_weight

    def state_key(self, observation: dict[str, Any]) -> str:
        opponent_signal = self.opponent_model.predict(observation)
        ball_x = _third(observation["ball_x"], observation["width"])
        ball_y_vs_agent = _bucket(observation["ball_y"] - observation["agent_y"])
        ball_y_vs_opponent = _bucket(observation["ball_y"] - observation["opponent_y"])
        score = _score_bucket(observation["score_diff"])
        return "|".join(
            [
                f"ball_x={ball_x}",
                f"ball_y_agent={ball_y_vs_agent}",
                f"ball_y_opp={ball_y_vs_opponent}",
                f"vx={observation['ball_vx']}",
                f"vy={observation['ball_vy']}",
                f"score={score}",
                f"opp_next={opponent_signal['predicted_action']}",
                f"opp_winning={opponent_signal['predicted_winning_action']}",
            ]
        )

    def choose_action(self, state: str, training: bool = True) -> int:
        if training and self.random.random() < self.epsilon:
            return self.random.choice((-1, 0, 1))

        q_scores = self.q_values[state]
        if not self.use_policy:
            return INDEX_TO_ACTION[_argmax(q_scores)]

        policy_scores = self.policy_preferences[state]
        mixed_scores = [
            q_scores[index] + self.policy_weight * policy_scores[index]
            for index in range(3)
        ]
        return INDEX_TO_ACTION[_argmax(mixed_scores)]

    def optimize_value(self, state: str, action: int, reward: float, next_state: str, done: bool) -> float:
        action_index = ACTION_TO_INDEX[action]
        future_value = 0.0 if done else max(self.q_values[next_state])
        target = reward + self.discount * future_value

        old_q = self.q_values[state][action_index]
        td_error = target - old_q
        self.q_values[state][action_index] = old_q + self.learning_rate * td_error

        old_v = self.state_values[state]
        self.state_values[state] = old_v + self.learning_rate * (target - old_v)
        return td_error

    def optimize_policy(self, trajectory: list[dict[str, Any]], won: bool) -> None:
        running_return = 0.0
        outcome_bonus = 0.4 if won else -0.25
        for item in reversed(trajectory):
            running_return = item["reward"] + self.discount * running_return
            state = item["state"]
            action_index = ACTION_TO_INDEX[item["action"]]
            baseline = self.state_values[state]
            advantage = running_return + outcome_bonus - baseline
            probabilities = _softmax(self.policy_preferences[state])

            for index in range(3):
                direction = (1.0 if index == action_index else 0.0) - probabilities[index]
                self.policy_preferences[state][index] += self.policy_rate * advantage * direction

    def learn_from_episode(self, trajectory: list[dict[str, Any]], won: bool) -> None:
        self.games_trained += 1
        if won:
            self.games_won += 1
        self.optimize_policy(trajectory, won=won)
        self.epsilon = max(0.03, self.epsilon * 0.992)

    def value_report(self, limit: int = 8) -> list[dict[str, Any]]:
        rows = []
        for state, value in self.state_values.items():
            q_values = self.q_values[state]
            rows.append(
                {
                    "state": state,
                    "value": round(value, 4),
                    "best_action": INDEX_TO_ACTION[_argmax(q_values)],
                    "q_values": [round(v, 4) for v in q_values],
                }
            )
        return sorted(rows, key=lambda row: row["value"], reverse=True)[:limit]

    def to_json(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "policy_rate": self.policy_rate,
            "discount": self.discount,
            "epsilon": self.epsilon,
            "policy_weight": self.policy_weight,
            "use_policy": self.use_policy,
            "bias_mode": self.bias_mode,
            "opponent_prior_weight": self.opponent_prior_weight,
            "q_values": dict(self.q_values),
            "state_values": dict(self.state_values),
            "policy_preferences": dict(self.policy_preferences),
            "opponent_model": self.opponent_model.to_json(),
            "games_trained": self.games_trained,
            "games_won": self.games_won,
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "HybridPongAgent":
        agent = cls(
            learning_rate=float(payload.get("learning_rate", 0.18)),
            policy_rate=float(payload.get("policy_rate", 0.04)),
            discount=float(payload.get("discount", 0.94)),
            epsilon=float(payload.get("epsilon", 0.14)),
            policy_weight=float(payload.get("policy_weight", 0.35)),
            use_policy=bool(payload.get("use_policy", True)),
            bias_mode=str(payload.get("bias_mode", "balanced")),
            opponent_prior_weight=float(payload.get("opponent_prior_weight", 1.0)),
        )
        for key, value in payload.get("q_values", {}).items():
            agent.q_values[key] = [float(v) for v in value]
        for key, value in payload.get("state_values", {}).items():
            agent.state_values[key] = float(value)
        for key, value in payload.get("policy_preferences", {}).items():
            agent.policy_preferences[key] = [float(v) for v in value]
        agent.opponent_model = OpponentPatternModel.from_json(payload.get("opponent_model", {}))
        agent.games_trained = int(payload.get("games_trained", 0))
        agent.games_won = int(payload.get("games_won", 0))
        return agent

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HybridPongAgent":
        if not path.exists():
            return cls()
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))


def _softmax(values: list[float]) -> list[float]:
    max_value = max(values)
    exp_values = [math.exp(value - max_value) for value in values]
    total = sum(exp_values)
    return [value / total for value in exp_values]


def _argmax(values: list[float]) -> int:
    return max(range(len(values)), key=lambda index: values[index])


def _bucket(value: int) -> str:
    if value <= -2:
        return "far_above"
    if value == -1:
        return "above"
    if value == 0:
        return "aligned"
    if value == 1:
        return "below"
    return "far_below"


def _score_bucket(value: int) -> str:
    if value <= -2:
        return "losing_big"
    if value < 0:
        return "losing"
    if value == 0:
        return "tied"
    if value == 1:
        return "winning"
    return "winning_big"


def _third(position: int, size: int) -> str:
    if position < size / 3:
        return "left"
    if position < (2 * size) / 3:
        return "middle"
    return "right"
