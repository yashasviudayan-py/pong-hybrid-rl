from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time
import tty
import uuid
from pathlib import Path
from typing import Any

from pong_rl.agent import HybridPongAgent
from pong_rl.data import append_game_events, learn_from_real_games
from pong_rl.environment import GameConfig, PongEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Play terminal Pong against the saved RL model.")
    parser.add_argument("--model", type=Path, default=Path("data/pong_model.json"))
    parser.add_argument("--log", type=Path, default=Path("data/user_play_events.jsonl"))
    parser.add_argument("--bias", choices=("low", "balanced", "high"), default="low")
    parser.add_argument("--learn-after", action="store_true", help="Update and save the model from this game after it finishes.")
    parser.add_argument("--auto-user", action="store_true", help="Use a scripted user paddle for non-interactive testing.")
    parser.add_argument("--no-render", action="store_true", help="Do not draw the terminal board.")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=16)
    parser.add_argument("--winning-score", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--tick", type=float, default=0.055, help="Seconds per game step.")
    parser.add_argument("--user-speed", type=int, default=2, help="Cells your paddle moves per W/S press.")
    args = parser.parse_args()

    agent = HybridPongAgent.load(args.model)
    agent.apply_bias_mode(args.bias, preserve_epsilon=True)
    env = PongEnv(
        GameConfig(
            width=args.width,
            height=args.height,
            winning_score=args.winning_score,
            max_steps=args.max_steps,
        ),
        seed=args.seed,
    )
    game_id = f"user-game-{uuid.uuid4().hex[:10]}"
    events = play_game(env, agent, game_id, args.auto_user, args.no_render, args.tick, args.user_speed)
    append_game_events(args.log, events)

    if args.learn_after:
        report = learn_from_real_games(agent, events)
        agent.save(args.model)
        print(f"Learned from game: {report}")

    winner = events[-1]["winner"] if events else None
    final_score = events[-1]["score"] if events else [0, 0]
    print(f"Logged {len(events)} steps to {args.log}")
    print(f"Winner: {winner or 'none'} | model-user score: {final_score[0]}-{final_score[1]}")


def play_game(
    env: PongEnv,
    agent: HybridPongAgent,
    game_id: str,
    auto_user: bool,
    no_render: bool,
    tick: float,
    user_speed: int = 1,
) -> list[dict[str, Any]]:
    observation = env.reset()
    done = False
    quit_requested = False
    events: list[dict[str, Any]] = []

    if auto_user:
        while not done:
            if not no_render:
                render(env, "Auto-user mode")
            observation, done, event = step_once(env, agent, observation, game_id, scripted_user_action(env), user_speed)
            events.append(event)
            time.sleep(tick)
    else:
        print("Controls: W/S move your paddle, Q quits. You are the right paddle; model is left.")
        time.sleep(1.2)
        old_settings = termios.tcgetattr(sys.stdin)
        try:
            tty.setcbreak(sys.stdin.fileno())
            while not done and not quit_requested:
                if not no_render:
                    render(env, "W/S move, Q quits")
                user_action, quit_requested = read_user_action()
                observation, done, event = step_once(env, agent, observation, game_id, user_action, user_speed)
                events.append(event)
                time.sleep(tick)
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
            if not no_render:
                print("\033[?25h", end="")

    winner = "agent" if env.agent_score > env.opponent_score else "opponent" if env.opponent_score > env.agent_score else None
    if quit_requested:
        winner = None
    for event in events:
        event["winner"] = winner
    return events


def step_once(
    env: PongEnv,
    agent: HybridPongAgent,
    observation: dict[str, Any],
    game_id: str,
    user_action: int,
    user_speed: int = 1,
) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    before = dict(observation)
    state = agent.state_key(before)
    agent_action = agent.choose_action(state, training=False)
    next_observation, reward, done, info = env.step(agent_action, user_action, opponent_move=user_action * user_speed)
    event = {
        "game_id": game_id,
        "step": env.steps,
        "observation": before,
        "next_observation": dict(next_observation),
        "agent_action": agent_action,
        "opponent_action": user_action,
        "reward": reward,
        "done": done,
        "winner": info["winner"],
        "event": info["event"],
        "score": [info["agent_score"], info["opponent_score"]],
        "source": "terminal_user",
    }
    return next_observation, done, event


def read_user_action() -> tuple[int, bool]:
    action = 0
    quit_requested = False
    while select.select([sys.stdin], [], [], 0)[0]:
        char = sys.stdin.read(1).lower()
        if char == "w":
            action = -1
        elif char == "s":
            action = 1
        elif char == "q":
            quit_requested = True
    return action, quit_requested


def scripted_user_action(env: PongEnv, mistake_rate: float = 0.12) -> int:
    if env.random.random() < mistake_rate:
        return env.random.choice((-1, 0, 1))
    if env.ball_y < env.opponent_y:
        return -1
    if env.ball_y > env.opponent_y:
        return 1
    return 0


def render(env: PongEnv, message: str) -> None:
    print("\033[?25l\033[H\033[J", end="")
    print(f"RL model {env.agent_score}  |  user {env.opponent_score}    {message}")
    paddle_half = env.config.paddle_size // 2
    rows = []
    for y in range(env.config.height):
        row = []
        for x in range(env.config.width):
            if x == 0 and abs(y - env.agent_y) <= paddle_half:
                row.append("|")
            elif x == env.config.width - 1 and abs(y - env.opponent_y) <= paddle_half:
                row.append("|")
            elif x == env.ball_x and y == env.ball_y:
                row.append("O")
            else:
                row.append(" ")
        rows.append("".join(row))
    print("+" + "-" * env.config.width + "+")
    for row in rows:
        print("|" + row + "|")
    print("+" + "-" * env.config.width + "+")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nGame interrupted.")
