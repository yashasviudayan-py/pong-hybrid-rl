from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .environment import ACTIONS


def load_game_events(path: Path) -> list[dict[str, Any]]:
    """Load JSONL events from real games.

    Expected fields per line:
    observation, opponent_action, agent_action, reward, done, winner.
    Only observation and opponent_action are required for pattern learning.
    """

    if not path.exists():
        return []

    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        if "observation" not in event:
            raise ValueError(f"Missing observation at {path}:{line_number}")
        if "opponent_action" not in event:
            raise ValueError(f"Missing opponent_action at {path}:{line_number}")
        if int(event["opponent_action"]) not in ACTIONS:
            raise ValueError(f"opponent_action must be -1, 0, or 1 at {path}:{line_number}")
        events.append(event)
    return events


def load_real_game_events(path: Path, max_games: int | None = None) -> list[dict[str, Any]]:
    events = load_game_events(path)
    if max_games is None:
        return events

    selected: list[dict[str, Any]] = []
    seen_games: set[str] = set()
    synthetic_game_number = 0
    for event in events:
        game_id = event.get("game_id")
        if game_id is None:
            if not selected or selected[-1].get("done"):
                synthetic_game_number += 1
            game_id = f"game-{synthetic_game_number}"

        if str(game_id) not in seen_games:
            if len(seen_games) >= max_games:
                break
            seen_games.add(str(game_id))
        selected.append(event)
    return selected


def append_game_events(path: Path, events: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + "\n")


def learn_opponent_patterns(agent: Any, events: Iterable[dict[str, Any]]) -> int:
    learned = 0
    for event in events:
        observation = event["observation"]
        opponent_action = int(event["opponent_action"])
        opponent_won = event.get("winner") == "opponent"
        agent.opponent_model.update(observation, opponent_action, opponent_won=opponent_won)
        learned += 1
    return learned


def learn_from_real_games(agent: Any, events: list[dict[str, Any]], require_complete_rl_fields: bool = False) -> dict[str, Any]:
    learned_patterns = 0
    learned_value_steps = 0
    skipped_value_steps = 0
    games_seen: set[str] = set()
    current_trajectory: list[dict[str, Any]] = []
    current_game_id = None

    for index, event in enumerate(events):
        observation = event["observation"]
        game_id = event.get("game_id", current_game_id or "game-1")
        games_seen.add(str(game_id))

        opponent_action = int(event["opponent_action"])
        opponent_won = event.get("winner") == "opponent"
        agent.opponent_model.update(observation, opponent_action, opponent_won=opponent_won)
        learned_patterns += 1

        next_event = events[index + 1] if index + 1 < len(events) else None
        next_observation = event.get("next_observation")
        done = bool(event.get("done", False))
        same_game_next = next_event is not None and not done and next_event.get("game_id", game_id) == game_id
        if next_observation is None and same_game_next:
            next_observation = next_event["observation"]
        if next_observation is None and done:
            next_observation = observation

        has_rl_fields = "agent_action" in event and "reward" in event and next_observation is not None
        if has_rl_fields:
            state = agent.state_key(observation)
            action = int(event["agent_action"])
            reward = float(event["reward"])
            done = bool(event.get("done", False))
            next_state = agent.state_key(next_observation)
            td_error = agent.optimize_value(state, action, reward, next_state, done)
            current_trajectory.append(
                {
                    "state": state,
                    "action": action,
                    "reward": reward,
                    "next_state": next_state,
                    "td_error": td_error,
                }
            )
            learned_value_steps += 1
        else:
            skipped_value_steps += 1
            if require_complete_rl_fields:
                raise ValueError(
                    "Real-data RL learning requires agent_action, reward, and a next observation. "
                    "Pass only opponent_action when you want opponent-pattern learning only."
                )

        game_changed = next_event is not None and next_event.get("game_id", game_id) != game_id
        if current_trajectory and (done or game_changed or index == len(events) - 1):
            winner = event.get("winner")
            agent.learn_from_episode(current_trajectory, won=winner == "agent")
            current_trajectory = []

        if done and event.get("game_id") is None:
            current_game_id = f"game-{len(games_seen) + 1}"
        else:
            current_game_id = game_id

    return {
        "events_read": len(events),
        "real_games_seen": len(games_seen),
        "opponent_pattern_steps": learned_patterns,
        "value_policy_steps": learned_value_steps,
        "skipped_value_policy_steps": skipped_value_steps,
    }
