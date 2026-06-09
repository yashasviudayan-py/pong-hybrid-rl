from __future__ import annotations

import argparse
import json
from pathlib import Path

from pong_rl.training import evaluate_agent, train_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a hybrid value/policy Pong model.")
    parser.add_argument("--games", type=int, default=100, help="Number of training games to run.")
    parser.add_argument("--model", type=Path, default=Path("data/pong_model.json"), help="Path to the saved model.")
    parser.add_argument("--game-log", type=Path, default=Path("data/game_events.jsonl"), help="JSONL data from previous games.")
    parser.add_argument("--value-only", action="store_true", help="Disable policy preferences and rely only on Q values.")
    parser.add_argument("--bias", choices=("low", "balanced", "high"), default="balanced", help="How strongly the model should trust its own learned assumptions.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for repeatable training.")
    args = parser.parse_args()

    use_policy = not args.value_only
    report = train_agent(
        model_path=args.model,
        games=args.games,
        game_log_path=args.game_log,
        seed=args.seed,
        use_policy=use_policy,
        bias_mode=args.bias,
    )
    evaluation = evaluate_agent(args.model, games=25, seed=args.seed + 100, use_policy=use_policy, bias_mode=args.bias)
    print(json.dumps({"training": report, "evaluation": evaluation}, indent=2))


if __name__ == "__main__":
    main()
