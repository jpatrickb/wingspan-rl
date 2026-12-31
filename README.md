# wingspan-rl

Unofficial, fan-made simulator of the **Wingspan base game** (1–5 players)
with a Gymnasium-style reinforcement-learning environment and a cloneable
engine for MCTS / AlphaZero-style search. **This is not an official
Stonemaier product**; not affiliated with or endorsed by Stonemaier Games.
See the license/fan-project notice at the bottom before redistributing.

## What's implemented

- All **170 base-game birds** (116 brown / 36 white / 12 pink / 6 no power),
  **26 bonus cards**, and **16 round-goal faces** (8 double-sided tiles),
  with factual attributes: habitats, food cost (incl. wild and slash costs),
  points, nest type, egg limit, wingspan, power color, predator/flocking flags.
- Every distinct base-game power effect (66 distinct power texts) is
  implemented in the engine: caching, tucking/flocking, predator hunting and
  dice-rolling, egg-laying variants, card drawing/discarding, bonus-card
  draws, moving birds, repeating powers, playing an additional bird,
  all-player and fewest-birds effects, the players+1 draft, and all pink
  "once between turns" triggers.
- Core rules: 4 rounds with 8/7/6/5 action cubes, habitat benefit tables with
  conversions, brown powers right-to-left, 5 food dice with split
  invertebrate/seed face, birdfeeder reroll rules (empty feeder; optional
  reroll when all remaining dice match), 3-card tray refilled at end of turn,
  egg costs by column (0/1/1/2/2), wild/slash/2-for-1 food payment, setup
  keep-birds-for-food choice, green (majority, tie-sharing) and blue
  (points-per-item, max 5) goal boards, final scoring incl. bonus cards and
  the unused-food tiebreak.
- Deterministic seeding throughout.

See [RULES_NOTES.md](RULES_NOTES.md) for exact-vs-approximated details and
open questions (e.g. pink-power resolution ordering, Anatomist printing).

## Sources

- Stonemaier Games Wingspan rules page:
  https://stonemaiergames.com/games/wingspan/rules/
- Wingsearch card dataset (GPL-3.0), itself derived from TawnyFrogmouth's
  BoardGameGeek bird-card spreadsheet:
  https://github.com/navarog/wingsearch ·
  https://boardgamegeek.com/filepage/193164/wingspan-bird-card-spreadsheet
- Fan-creation guidelines:
  https://stonemaiergames.com/games/wingspan/wingspan-fan-creations/

Card data in `src/wingspan_rl/data/cards.json` was normalized from Wingsearch
by `tools/transform_data.py`: filtered to the base game, flavor text/art/
rulings stripped, fields renamed. Factual attributes are retained, as are
the dataset's short mechanical power texts and bonus-card condition/VP
strings (bracket tokens like `[seed]` stand in for printed icons), which
the engine dispatches on. Because Wingsearch is GPL-3.0, `cards.json` is
GPL-3.0-only even though the code is MIT -- see NOTICE. Wingspan, its card
names, and game symbols are property of Stonemaier Games.

## Install / test

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python examples/rollout.py 2 42
```

Dependencies: numpy only at runtime. Gymnasium is not required (the env
implements the same reset/step protocol); wrap it if your stack needs a
real `gymnasium.Env`.

## RL interface

```python
from wingspan_rl import WingspanEnv, GreedyAgent, RandomAgent

env = WingspanEnv(num_players=2)          # goal_side="green" (default) or "blue"
obs, info = env.reset(seed=42)
while True:
    # info["player"] must decide; info["options"] labels the legal choices;
    # info["action_mask"] is a bool[512] mask over the discrete action space.
    action = my_policy(obs, info["action_mask"])
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated:
        print(info["scores"], info["rewards"])  # per-player terminal rewards
        break
```

**Actions** are discrete indices into the current decision's option list
(choice-based, two-phase: a main action, then each sub-choice — payment,
die selection, egg placement, power use/skip and targets — as its own step).
`MAX_ACTIONS = 512`; use the mask. Option labels are human-readable, which
also makes the env usable by LLM agents.

**Observation** is a fixed 850-float vector from the deciding player's
perspective: global state (round, feeder dice, deck/tray sizes, goals) 16 ·
own food 5 · own hand one-hot 170 · own bonus cards one-hot 26 · tray
3×26 bird features · own board 15×29 (bird features + eggs/cached/tucked) ·
up to 4 opponent summaries ×24 (public info only) · decision-kind one-hot 24.
Bird features (26): points, egg limit, wingspan, total cost, habitats,
nest one-hot, power color one-hot, predator/flocking, per-food cost,
slash/wild flags — all normalized to roughly [0, 1].

**Reward** is 0 until the game ends, then per player
`(own total − mean opponent total) / 10` (single-player: `total / 10`),
returned as a dict in `info["rewards"]`; the scalar reward is for the player
who made the final decision. For self-play, route each step to
`info["player"]`'s policy. Shaped rewards (e.g. Δscore estimate) are easy to
layer on via `env.game` state.

**Baselines**: `RandomAgent` and a heuristic `GreedyAgent` (plays
high-value affordable birds, uses powers, lays eggs). Greedy beats random by
roughly 30 points/game in 2-player self-checks.

## Cloneable state and search

The engine is an explicit state machine, not a generator: game state is
plain data plus a stack of resumable rule frames, so `Game.clone()` (and
`WingspanEnv.clone()`) copies the full state -- including mid-power and
mid-pink-response continuations and the RNG state -- in roughly **50 µs**
mid-game (measured on the development VM; 2- and 5-player states alike).
Stepping or mutating a clone never affects the original, and identical
choices from a clone reproduce identical outcomes. `tests/test_clone.py`
covers independence, cloning inside power/pink resolution, and determinism
after clone.

`examples/mcts_demo.py` is a small UCT search built on cloning (tree nodes
hold cloned games; rollouts play random choices on clones). Two caveats
for serious search: clones are perfect-information (deck order and hidden
hands copied as-is), so hidden-information determinization is on you; and
rollouts are uniform random, so values are crude.

## Training sketch

Any masked discrete-action algorithm works (PPO with action masking, DQN
with illegal-action suppression, or AlphaZero-style search over the choice
tree using `clone()`). A typical loop: vectorize `WingspanEnv` instances,
share one policy across seats for self-play, and train on the terminal
score-difference reward.

## License and fan-project notice

The original source code is licensed under the MIT License (see
[LICENSE](LICENSE)). `src/wingspan_rl/data/cards.json` is adapted from the
Wingsearch dataset (itself derived from TawnyFrogmouth's BoardGameGeek
bird-card spreadsheet) and is licensed under GPL-3.0-only (see
[LICENSES/GPL-3.0.txt](LICENSES/GPL-3.0.txt) and [NOTICE](NOTICE) for
provenance and modifications).

Neither license grants any rights in Wingspan or other Stonemaier Games
intellectual property. **This is not an official Stonemaier product.** This
is an unofficial, fan-made research project, not affiliated with, endorsed
by, or sponsored by Stonemaier Games. Wingspan and Stonemaier Games are
trademarks of their respective owners; card names and game mechanics are
used only to identify and simulate the game for research. No official art,
icons, or flavor text are included.
