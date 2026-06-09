from __future__ import annotations

import argparse
import json
from pathlib import Path

from pong_rl.agent import HybridPongAgent
from pong_rl.data import learn_from_real_games, load_real_game_events


def main() -> None:
    parser = argparse.ArgumentParser(description="Feed real-world Pong games into the saved RL model.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL file containing real Pong game events.")
    parser.add_argument("--model", type=Path, default=Path("data/pong_model.json"), help="Path to the saved model.")
    parser.add_argument("--games", type=int, default=100, help="Maximum number of real games to read.")
    parser.add_argument("--bias", choices=("low", "balanced", "high"), default="low", help="Low trusts real data most; high uses more learned policy assumptions.")
    parser.add_argument("--value-only", action="store_true", help="Update value functions but do not use policy preferences when selecting actions.")
    parser.add_argument("--strict-rl", action="store_true", help="Fail if an event is missing agent_action, reward, or next observation.")
    args = parser.parse_args()

    agent = HybridPongAgent.load(args.model)
    agent.use_policy = not args.value_only
    agent.apply_bias_mode(args.bias)

    events = load_real_game_events(args.input, max_games=args.games)
    report = learn_from_real_games(agent, events, require_complete_rl_fields=args.strict_rl)
    agent.save(args.model)

    print(
        json.dumps(
            {
                "real_data_training": report,
                "model_path": str(args.model),
                "bias_mode": agent.bias_mode,
                "policy_enabled": agent.use_policy,
                "states_learned": len(agent.state_values),
                "opponent_contexts": len(agent.opponent_model.counts),
                "top_value_states": agent.value_report(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
