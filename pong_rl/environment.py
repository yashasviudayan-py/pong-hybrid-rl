from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


ACTIONS = (-1, 0, 1)
ACTION_NAMES = {-1: "up", 0: "stay", 1: "down"}
ACTION_TO_INDEX = {-1: 0, 0: 1, 1: 2}
INDEX_TO_ACTION = {0: -1, 1: 0, 2: 1}


@dataclass(frozen=True)
class GameConfig:
    width: int = 12
    height: int = 10
    paddle_size: int = 3
    winning_score: int = 3
    max_steps: int = 500


class PongEnv:
    """Small Pong simulator for training and testing the RL loop.

    The agent controls the left paddle. The opponent controls the right paddle.
    """

    def __init__(self, config: GameConfig | None = None, seed: int | None = None) -> None:
        self.config = config or GameConfig()
        self.random = random.Random(seed)
        self.agent_score = 0
        self.opponent_score = 0
        self.steps = 0
        self.agent_y = 0
        self.opponent_y = 0
        self.ball_x = 0
        self.ball_y = 0
        self.ball_vx = 1
        self.ball_vy = 1
        self.last_opponent_action = 0

    def reset(self, keep_score: bool = False) -> dict[str, Any]:
        if not keep_score:
            self.agent_score = 0
            self.opponent_score = 0
        self.steps = 0
        self.agent_y = self.config.height // 2
        self.opponent_y = self.config.height // 2
        self.ball_x = self.config.width // 2
        self.ball_y = self.random.randrange(1, self.config.height - 1)
        self.ball_vx = self.random.choice((-1, 1))
        self.ball_vy = self.random.choice((-1, 1))
        self.last_opponent_action = 0
        return self.observe()

    def observe(self) -> dict[str, Any]:
        return {
            "ball_x": self.ball_x,
            "ball_y": self.ball_y,
            "ball_vx": self.ball_vx,
            "ball_vy": self.ball_vy,
            "agent_y": self.agent_y,
            "opponent_y": self.opponent_y,
            "agent_score": self.agent_score,
            "opponent_score": self.opponent_score,
            "score_diff": self.agent_score - self.opponent_score,
            "last_opponent_action": self.last_opponent_action,
            "width": self.config.width,
            "height": self.config.height,
        }

    def scripted_opponent_action(self, mistake_rate: float = 0.18) -> int:
        if self.random.random() < mistake_rate:
            return self.random.choice(ACTIONS)
        if self.ball_y < self.opponent_y:
            return -1
        if self.ball_y > self.opponent_y:
            return 1
        return 0

    def step(self, agent_action: int, opponent_action: int | None = None, opponent_move: int | None = None) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        opponent_action = self.scripted_opponent_action() if opponent_action is None else opponent_action
        agent_action = _clamp_action(agent_action)
        opponent_action = _clamp_action(opponent_action)
        self.last_opponent_action = opponent_action

        # The recorded opponent_action stays as a single up/down/stay direction so the
        # model's learned view of the opponent is unchanged, but opponent_move lets a
        # human paddle physically travel more than one cell per tick for responsiveness.
        move = opponent_action if opponent_move is None else opponent_move
        self.agent_y = _clamp(self.agent_y + agent_action, 0, self.config.height - 1)
        self.opponent_y = _clamp(self.opponent_y + move, 0, self.config.height - 1)

        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy
        self.steps += 1

        reward = -0.002
        event = "rally"

        if self.ball_y <= 0:
            self.ball_y = 0
            self.ball_vy = abs(self.ball_vy)
        elif self.ball_y >= self.config.height - 1:
            self.ball_y = self.config.height - 1
            self.ball_vy = -abs(self.ball_vy)

        paddle_half = self.config.paddle_size // 2
        if self.ball_x <= 0:
            if abs(self.ball_y - self.agent_y) <= paddle_half:
                self.ball_x = 0
                self.ball_vx = abs(self.ball_vx)
                self.ball_vy = _spin(self.ball_y, self.agent_y, self.ball_vy)
                reward += 0.15
                event = "agent_hit"
            else:
                self.opponent_score += 1
                reward -= 1.0
                event = "opponent_point"
                self._serve_toward_agent()
        elif self.ball_x >= self.config.width - 1:
            if abs(self.ball_y - self.opponent_y) <= paddle_half:
                self.ball_x = self.config.width - 1
                self.ball_vx = -abs(self.ball_vx)
                self.ball_vy = _spin(self.ball_y, self.opponent_y, self.ball_vy)
                reward -= 0.04
                event = "opponent_hit"
            else:
                self.agent_score += 1
                reward += 1.0
                event = "agent_point"
                self._serve_toward_opponent()

        done = (
            self.agent_score >= self.config.winning_score
            or self.opponent_score >= self.config.winning_score
            or self.steps >= self.config.max_steps
        )
        if done and self.agent_score > self.opponent_score:
            reward += 1.5
        elif done and self.agent_score < self.opponent_score:
            reward -= 1.5

        info = {
            "event": event,
            "agent_score": self.agent_score,
            "opponent_score": self.opponent_score,
            "winner": "agent" if done and self.agent_score > self.opponent_score else "opponent" if done and self.opponent_score > self.agent_score else None,
        }
        return self.observe(), reward, done, info

    def _serve_toward_agent(self) -> None:
        self.ball_x = self.config.width // 2
        self.ball_y = self.random.randrange(1, self.config.height - 1)
        self.ball_vx = -1
        self.ball_vy = self.random.choice((-1, 1))

    def _serve_toward_opponent(self) -> None:
        self.ball_x = self.config.width // 2
        self.ball_y = self.random.randrange(1, self.config.height - 1)
        self.ball_vx = 1
        self.ball_vy = self.random.choice((-1, 1))


def _spin(ball_y: int, paddle_y: int, current_vy: int) -> int:
    if ball_y < paddle_y:
        return -1
    if ball_y > paddle_y:
        return 1
    return current_vy


def _clamp_action(action: int) -> int:
    if action < 0:
        return -1
    if action > 0:
        return 1
    return 0


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))
