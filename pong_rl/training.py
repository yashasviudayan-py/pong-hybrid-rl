from __future__ import annotations

from pathlib import Path
from typing import Any

from .agent import HybridPongAgent
from .data import append_game_events, learn_opponent_patterns, load_game_events
from .environment import PongEnv


def train_agent(
    model_path: Path,
    games: int = 100,
    game_log_path: Path | None = None,
    seed: int | None = 7,
    use_policy: bool = True,
    bias_mode: str = "balanced",
) -> dict[str, Any]:
    agent = HybridPongAgent.load(model_path)
    agent.use_policy = use_policy
    agent.apply_bias_mode(bias_mode)

    if game_log_path is not None:
        learned_events = learn_opponent_patterns(agent, load_game_events(game_log_path))
    else:
        learned_events = 0

    env = PongEnv(seed=seed)
    wins = 0
    generated_events: list[dict[str, Any]] = []

    for _ in range(games):
        observation = env.reset()
        done = False
        trajectory: list[dict[str, Any]] = []
        episode_events: list[dict[str, Any]] = []

        while not done:
            state = agent.state_key(observation)
            action = agent.choose_action(state, training=True)
            before = dict(observation)
            next_observation, reward, done, info = env.step(action)
            next_state = agent.state_key(next_observation)
            td_error = agent.optimize_value(state, action, reward, next_state, done)

            opponent_action = int(next_observation["last_opponent_action"])
            agent.opponent_model.update(before, opponent_action, opponent_won=info["winner"] == "opponent")

            trajectory.append(
                {
                    "state": state,
                    "action": action,
                    "reward": reward,
                    "next_state": next_state,
                    "td_error": td_error,
                }
            )
            episode_events.append(
                {
                    "observation": before,
                    "agent_action": action,
                    "opponent_action": opponent_action,
                    "reward": reward,
                    "done": done,
                    "winner": info["winner"],
                    "event": info["event"],
                }
            )
            observation = next_observation

        won = env.agent_score > env.opponent_score
        wins += int(won)
        agent.learn_from_episode(trajectory, won=won)
        for event in episode_events:
            event["winner"] = "agent" if won else "opponent"
        generated_events.extend(episode_events)

    agent.save(model_path)
    if game_log_path is not None:
        append_game_events(game_log_path, generated_events)

    return {
        "games_this_run": games,
        "wins_this_run": wins,
        "win_rate_this_run": wins / games if games else 0.0,
        "total_games_trained": agent.games_trained,
        "total_games_won": agent.games_won,
        "learned_external_events": learned_events,
        "states_learned": len(agent.state_values),
        "opponent_contexts": len(agent.opponent_model.counts),
        "epsilon_after_training": agent.epsilon,
        "bias_mode": agent.bias_mode,
        "top_value_states": agent.value_report(),
    }


def evaluate_agent(
    model_path: Path,
    games: int = 25,
    seed: int | None = 11,
    use_policy: bool = True,
    bias_mode: str | None = None,
) -> dict[str, Any]:
    agent = HybridPongAgent.load(model_path)
    agent.use_policy = use_policy
    if bias_mode is not None:
        agent.apply_bias_mode(bias_mode, preserve_epsilon=True)
    env = PongEnv(seed=seed)
    wins = 0
    total_steps = 0

    for _ in range(games):
        observation = env.reset()
        done = False
        while not done:
            state = agent.state_key(observation)
            action = agent.choose_action(state, training=False)
            observation, _, done, _ = env.step(action)
            total_steps += 1
        wins += int(env.agent_score > env.opponent_score)

    return {
        "games": games,
        "wins": wins,
        "win_rate": wins / games if games else 0.0,
        "average_steps": total_steps / games if games else 0.0,
        "policy_enabled": use_policy,
        "bias_mode": agent.bias_mode,
    }
