from __future__ import annotations

import argparse
import json
from pathlib import Path

from pong_rl.agent import HybridPongAgent
from pong_rl.environment import PongEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Use the saved model in the next Pong game.")
    parser.add_argument("--model", type=Path, default=Path("data/pong_model.json"))
    parser.add_argument("--bias", choices=("low", "balanced", "high"), default=None, help="Override the saved model's bias mode.")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    agent = HybridPongAgent.load(args.model)
    if args.bias is not None:
        agent.apply_bias_mode(args.bias, preserve_epsilon=True)
    env = PongEnv(seed=args.seed)
    observation = env.reset()
    done = False
    steps = []

    while not done:
        state = agent.state_key(observation)
        action = agent.choose_action(state, training=False)
        next_observation, reward, done, info = env.step(action)
        opponent_prediction = agent.opponent_model.predict(observation)
        steps.append(
            {
                "state": state,
                "action": action,
                "opponent_prediction": opponent_prediction,
                "reward": reward,
                "event": info["event"],
                "score": [info["agent_score"], info["opponent_score"]],
            }
        )
        observation = next_observation

    print(
        json.dumps(
            {
                "winner": "agent" if env.agent_score > env.opponent_score else "opponent",
                "final_score": [env.agent_score, env.opponent_score],
                "bias_mode": agent.bias_mode,
                "steps": steps[:20],
                "step_count": len(steps),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
