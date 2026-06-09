from __future__ import annotations

from collections import defaultdict
from typing import Any

from .environment import ACTIONS


class OpponentPatternModel:
    """Learns what the other player tends to do in similar states."""

    def __init__(self, prior_weight: float = 1.0) -> None:
        self.prior_weight = prior_weight
        self.counts: dict[str, list[float]] = defaultdict(self._prior_counts)
        self.win_counts: dict[str, list[float]] = defaultdict(self._prior_counts)

    def _prior_counts(self) -> list[float]:
        return [self.prior_weight, self.prior_weight, self.prior_weight]

    def context_key(self, observation: dict[str, Any]) -> str:
        rel_ball = _bucket(observation["ball_y"] - observation["opponent_y"])
        rel_agent = _bucket(observation["ball_y"] - observation["agent_y"])
        ball_side = _third(observation["ball_x"], observation["width"])
        return "|".join(
            [
                f"ball_side={ball_side}",
                f"ball_vx={observation['ball_vx']}",
                f"ball_vy={observation['ball_vy']}",
                f"ball_vs_opp={rel_ball}",
                f"ball_vs_agent={rel_agent}",
            ]
        )

    def update(self, observation: dict[str, Any], opponent_action: int, opponent_won: bool = False) -> None:
        key = self.context_key(observation)
        index = opponent_action + 1
        self.counts[key][index] += 1.0
        if opponent_won:
            self.win_counts[key][index] += 1.0

    def predict(self, observation: dict[str, Any]) -> dict[str, Any]:
        key = self.context_key(observation)
        counts = self.counts[key]
        total = sum(counts)
        probabilities = [count / total for count in counts]

        win_counts = self.win_counts[key]
        win_total = sum(win_counts)
        win_probabilities = [count / win_total for count in win_counts]
        best_index = max(range(3), key=lambda i: probabilities[i])
        best_winning_index = max(range(3), key=lambda i: win_probabilities[i])
        return {
            "context": key,
            "predicted_action": ACTIONS[best_index],
            "predicted_winning_action": ACTIONS[best_winning_index],
            "action_probabilities": {-1: probabilities[0], 0: probabilities[1], 1: probabilities[2]},
            "winning_action_probabilities": {-1: win_probabilities[0], 0: win_probabilities[1], 1: win_probabilities[2]},
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "prior_weight": self.prior_weight,
            "counts": dict(self.counts),
            "win_counts": dict(self.win_counts),
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "OpponentPatternModel":
        model = cls(prior_weight=float(payload.get("prior_weight", 1.0)))
        for key, value in payload.get("counts", {}).items():
            model.counts[key] = [float(v) for v in value]
        for key, value in payload.get("win_counts", {}).items():
            model.win_counts[key] = [float(v) for v in value]
        return model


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


def _third(position: int, size: int) -> str:
    if position < size / 3:
        return "left"
    if position < (2 * size) / 3:
        return "middle"
    return "right"
