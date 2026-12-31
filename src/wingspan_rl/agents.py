"""Baseline agents: uniform random and a simple greedy heuristic."""
from __future__ import annotations

import random

from .cards import BIRDS


class RandomAgent:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def act(self, env, obs, info):
        return self.rng.randrange(len(info["options"]))


class GreedyAgent:
    """Heuristic: play affordable high-point birds, use powers, prefer
    eggs/cards/food actions by rough point value, keep more setup cards."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def act(self, env, obs, info):
        g = env.game
        d = g.decision
        opts = d.options
        if d.kind == "action":
            best, best_score = 0, -1e9
            for i, o in enumerate(opts):
                if o.data[0] == "play":
                    bird = BIRDS[o.data[1]]
                    score = bird.points + 0.5 * bird.egg_limit - bird.total_food_cost
                elif o.data[0] == "grassland":
                    row = g.players[d.player].board["grassland"]
                    score = 1.0 + len(row) if any(pb.eggs < pb.bird.egg_limit
                              for h in ("forest","grassland","wetland")
                              for pb in g.players[d.player].board[h]) else -5
                elif o.data[0] == "wetland":
                    score = 1.2 if len(g.players[d.player].hand) < 4 else 0.2
                else:
                    score = 1.5 if sum(g.players[d.player].food.values()) < 4 else 0.2
                score += self.rng.random() * 0.1
                if score > best_score:
                    best, best_score = i, score
            return best
        if d.kind == "power":
            return 0  # always use
        if d.kind == "setup_keep":
            # keep the most birds, then most points
            return max(range(len(opts)),
                       key=lambda i: (min(len(opts[i].data[0]), 3),
                                      sum(BIRDS[c].points for c in opts[i].data[0])
                                      - sum(BIRDS[c].total_food_cost for c in opts[i].data[0])))
        if d.kind == "conversion":
            return 0
        if d.kind == "lay_egg":
            # prefer a bird that already has eggs / high capacity; never lose eggs
            real = [i for i, o in enumerate(opts) if o.data is not None]
            return real[0] if real else 0
        return self.rng.randrange(len(opts))
