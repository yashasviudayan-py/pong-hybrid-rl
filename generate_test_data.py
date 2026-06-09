from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from pong_rl.agent import HybridPongAgent
from pong_rl.data import append_game_events
from pong_rl.environment import GameConfig, PongEnv
from play_terminal_game import scripted_user_action, step_once


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Pong play data for testing the RL pipeline.")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--model", type=Path, default=Path("data/pong_model.json"))
    parser.add_argument("--output", type=Path, default=Path("data/test_play_events.jsonl"))
    parser.add_argument("--bias", choices=("low", "balanced", "high"), default="low")
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=16)
    parser.add_argument("--winning-score", type=int, default=5)
    args = parser.parse_args()

    agent = HybridPongAgent.load(args.model)
    agent.apply_bias_mode(args.bias, preserve_epsilon=True)
    all_events = []
    model_wins = 0

    for game_index in range(args.games):
        env = PongEnv(
            GameConfig(width=args.width, height=args.height, winning_score=args.winning_score),
            seed=args.seed + game_index,
        )
        observation = env.reset()
        done = False
        game_id = f"generated-game-{uuid.uuid4().hex[:10]}"
        game_events = []
        while not done:
            observation, done, event = step_once(env, agent, observation, game_id, scripted_user_action(env))
            event["source"] = "generated_test_play"
            game_events.append(event)

        winner = "agent" if env.agent_score > env.opponent_score else "opponent" if env.opponent_score > env.agent_score else None
        model_wins += int(winner == "agent")
        for event in game_events:
            event["winner"] = winner
        all_events.extend(game_events)

    append_game_events(args.output, all_events)
    print(
        json.dumps(
            {
                "games": args.games,
                "events_written": len(all_events),
                "output": str(args.output),
                "model_wins": model_wins,
                "model_win_rate": model_wins / args.games if args.games else 0.0,
                "bias_mode": agent.bias_mode,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
