<div align="center">

<img src="assets/banner.svg" alt="Pong Hybrid RL" width="100%" />

# 🏓 Pong Hybrid RL

**A self-learning Pong agent that blends value-based *and* policy-based reinforcement learning — then dares you to beat it in your terminal.**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies: none](https://img.shields.io/badge/dependencies-stdlib%20only-success)](pyproject.toml)
[![Platform: Unix](https://img.shields.io/badge/interactive%20play-macOS%20%7C%20Linux-lightgrey)](#-play-against-the-model)
[![Style: pure RL](https://img.shields.io/badge/RL-value%20%2B%20policy%20hybrid-ff5edf)](#-how-the-agent-learns)

</div>

---

## ✨ What is this?

`pong-hybrid-rl` is a tiny, dependency-free Pong universe with a reinforcement-learning brain. The agent learns to play from experience using a **hybrid** of two classic RL families at once:

- 🧮 **Value learning** — `state_values` judge whether a situation is good or bad, and `q_values` estimate the payoff of each action in that situation.
- 🎯 **Policy learning** — `policy_preferences` are stored *separately* from the value function, so you can rely on the learned policy or switch to a pure value-only agent.
- 🕵️ **Opponent modeling** — an `OpponentPatternModel` learns how *its opponent* (that's you!) tends to react in similar states, weighting moves that show up in games the opponent won.
- 💾 **Persistence** — the whole brain is serialized to `data/pong_model.json` and reloaded next time, so it keeps getting better across sessions.

Then you can sit down and **play it live in your terminal**, with every rally logged so the model can learn from *your* style.

---

## 🚀 Quickstart

```bash
# 1. Clone
git clone https://github.com/yashasviudayan-py/pong-hybrid-rl.git
cd pong-hybrid-rl

# 2. (Optional) editable install — there are NO third-party dependencies
pip install -e .

# 3. Play against the pre-trained model that ships in data/
python3 play_terminal_game.py --bias low --learn-after
```

> **No `pip install` of dependencies is required** — the entire project runs on the Python standard library. Python **3.10+** is needed for the modern type-hint syntax, and interactive play uses Unix terminal features (**macOS / Linux**).

---

## 🎮 Play Against the Model

```bash
python3 play_terminal_game.py --bias low --learn-after
```

| Key | Action            |
|-----|-------------------|
| `W` | Move your paddle up   |
| `S` | Move your paddle down |
| `Q` | Quit                  |

- You are the **right paddle**; the RL model is the **left paddle**. The ball is `O`.
- First player to **5 points** wins.
- `--learn-after` makes the model **learn from your game immediately** and save the updated brain — so the more you play, the more it adapts to you.

### Paddle feels sluggish? Tune it.

Each `W`/`S` press moves your paddle `--user-speed` cells per tick (default **2**), and `--tick` controls game speed:

```bash
# Easier: faster paddle, slower ball
python3 play_terminal_game.py --bias low --learn-after --user-speed 3 --tick 0.08
```

Want a fixed difficulty with no learning from you? Just drop `--learn-after`.

<details>
<summary><b>All <code>play_terminal_game.py</code> flags</b></summary>

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `data/pong_model.json` | Model file to load |
| `--log` | `data/user_play_events.jsonl` | Where rallies are logged |
| `--bias` | `low` | Model-assumption mode: `low` / `balanced` / `high` |
| `--learn-after` | off | Learn from this game and re-save the model |
| `--user-speed` | `2` | Cells your paddle moves per key press |
| `--tick` | `0.055` | Seconds per game step |
| `--winning-score` | `5` | Points needed to win |
| `--width` / `--height` | `32` / `16` | Board size |
| `--no-render` | off | Don't draw the board (for testing) |
| `--auto-user` | off | Scripted opponent for non-interactive runs |

</details>

---

## 🧠 How the Agent Learns

```
            ┌─────────────────────────────────────────────┐
            │              HybridPongAgent                 │
            │                                              │
   state ──▶│  value head:  state_values + q_values        │──▶ action
            │  policy head: policy_preferences (separable) │
            │  opponent:    OpponentPatternModel           │
            └─────────────────────────────────────────────┘
                       ▲                         │
                       │   reward, next_state    ▼
            ┌─────────────────────────────────────────────┐
            │            PongEnv  (game world)             │
            └─────────────────────────────────────────────┘
```

The agent improves through two cooperating updates:

1. **`optimize_value`** — value-based optimization of `state_values` / `q_values`.
2. **`optimize_policy`** — policy-based optimization kept independent of the value function (disable it entirely with `--value-only`).

**Bias modes** trade off how much the model assumes vs. how much it trusts observed data:

| Mode | Priors | Exploration | Policy influence | Best for |
|------|--------|-------------|------------------|----------|
| `low` | weak | low | small | clean real player data |
| `balanced` | medium | medium | medium | simulators / mixed data |
| `high` | strong | high | strong | sparse data or complex patterns |

---

## 🏋️ Train, Feed Data & Replay

### Run training games
```bash
python3 train.py --games 100              # hybrid value + policy
python3 train.py --games 100 --value-only # value function only, no policy
```
Loads any existing model, trains, saves the improvement, and prints a training + evaluation report.

### Feed real-world games into the model
```bash
python3 learn_from_real_data.py --input data/real_pong_games.jsonl --games 100 --bias low
```
Add `--strict-rl` to fail loudly on incomplete RL rows.

### Replay the learned policy (no exploration)
```bash
python3 play_next_game.py --bias low
```

### Generate synthetic test data
```bash
python3 generate_test_data.py --games 100 --output data/test_play_events.jsonl --bias low
python3 learn_from_real_data.py --input data/test_play_events.jsonl --games 100 --bias low
```

---

## 📦 Project Layout

```
pong-hybrid-rl/
├── pong_rl/                  # the RL engine (importable package)
│   ├── agent.py             #   HybridPongAgent: value + policy heads
│   ├── environment.py       #   PongEnv: the game simulator
│   ├── opponent_model.py    #   OpponentPatternModel
│   ├── training.py          #   train_agent / evaluate_agent
│   └── data.py              #   load + learn from real game logs
├── play_terminal_game.py     # 🎮 play live against the model
├── train.py                  # 🏋️ run training games
├── play_next_game.py         # ▶️  replay the learned policy
├── learn_from_real_data.py   # 📥 ingest real player telemetry
├── generate_test_data.py     # 🧪 synthesize play data
├── data/
│   ├── pong_model.json      # pre-trained model (play immediately)
│   └── game_events.jsonl    # training dataset
├── assets/                   # logo + banner
├── pyproject.toml
├── LICENSE                   # Apache-2.0
└── NOTICE
```

---

## 🗂️ Game Telemetry Format

Real telemetry lives as JSON lines (e.g. in `data/game_events.jsonl`):

```json
{"game_id":"game-001","observation":{"ball_x":5,"ball_y":3,"ball_vx":-1,"ball_vy":1,"agent_y":4,"opponent_y":3,"agent_score":1,"opponent_score":0,"score_diff":1,"last_opponent_action":0,"width":12,"height":10},"next_observation":{"ball_x":4,"ball_y":4,"ball_vx":-1,"ball_vy":1,"agent_y":3,"opponent_y":4,"agent_score":1,"opponent_score":0,"score_diff":1,"last_opponent_action":1,"width":12,"height":10},"agent_action":-1,"opponent_action":1,"reward":0.15,"done":false,"winner":null}
```

| Field | Required | Meaning |
|-------|----------|---------|
| `observation` | ✅ | state before the action |
| `opponent_action` | ✅ | `-1` up · `0` stay · `1` down |
| `agent_action` | optional | the RL agent's move |
| `reward` | optional | scalar reward |
| `next_observation` | recommended | enables direct offline RL updates |
| `game_id` | recommended | groups events into games |
| `winner` | optional | `agent` or `opponent` (winning opponent moves get reinforced) |

---

## 🤝 Contributing

Issues and PRs are welcome! Because the project is pure standard library, getting started is just `git clone` + `python3`. Please keep contributions dependency-free where possible.

## 📜 License

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

<div align="center">

<img src="assets/logo.svg" alt="logo" width="96" />

*Built with reinforcement learning and a lot of rallies.*

</div>
