"""Gymnasium-style RL environment (gymnasium itself is NOT required).

Action space: Discrete(MAX_ACTIONS). At each step the legal choices are the
current decision's options, in order; `info["action_mask"]` marks legal
indices and `info["options"]` gives their labels. Illegal actions raise.
Observation: fixed-size float vector from the perspective of the player who
must decide (`info["player"]`); layout documented in README.md.
Reward: 0 until game end, then (own total - mean opponent total) / 10 for
each player, delivered on the final step as a dict in info["rewards"];
the scalar reward returned is for the player who made the last decision.
For single-player games the reward is total / 10.
"""
from __future__ import annotations

import numpy as np

from .cards import BIRDS, BONUS_CARDS, FOODS, HABITATS
from .engine import GOAL_TILES, Game

GOAL_INDEX = {g: i for i, pair in enumerate(GOAL_TILES) for g in pair}

MAX_ACTIONS = 512
NEST_INDEX = {"platform": 0, "bowl": 1, "cavity": 2, "ground": 3, "wild": 4, "none": 5}
COLOR_INDEX = {"brown": 0, "white": 1, "pink": 2, "none": 3}


def bird_features(bird):
    f = [bird.points / 10, bird.egg_limit / 6, bird.wingspan / 300,
         bird.total_food_cost / 3]
    f += [1.0 if h in bird.habitats else 0.0 for h in HABITATS]
    nest = [0.0] * 6; nest[NEST_INDEX[bird.nest]] = 1.0; f += nest
    color = [0.0] * 4; color[COLOR_INDEX[bird.power_color]] = 1.0; f += color
    f += [float(bird.predator), float(bird.flocking)]
    cost = bird.food_cost
    f += [cost.get(food, 0) / 3 for food in FOODS]
    f += [1.0 if "slash" in cost else 0.0, cost.get("wild", 0) / 3]
    return f  # 26 features


BIRD_FEATURES = np.array([bird_features(b) for b in BIRDS], dtype=np.float32)
# obs layout sizes: global 16 | own food/hand/bonus 5+170+26 | tray 3*26 |
# own board 15*(26+3) | each opponent summary 24 (max 4) | decision kind 24
OBS_SIZE = 16 + 5 + 170 + 26 + 3 * 26 + 15 * 29 + 4 * 24 + 24
DECISION_KINDS = ["setup_bonus", "setup_keep", "action", "payment", "gain_die",
                  "gain_feeder_specific", "cache_choice", "lay_egg", "draw_card",
                  "discard_card", "discard_egg", "conversion", "pay_food", "power",
                  "tuck_card", "bonus_keep", "additional_bird", "move_bird",
                  "repeat", "trade", "gain_supply_choice", "choose_player",
                  "draft_card", "other"]


class WingspanEnv:
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, num_players=2, goal_side="green"):
        self.num_players = num_players
        self.goal_side = goal_side
        self.game: Game | None = None
        self.action_space_n = MAX_ACTIONS
        self.observation_space_shape = (OBS_SIZE,)

    def reset(self, seed=None, options=None):
        self.game = Game(self.num_players, seed=seed, goal_side=self.goal_side)
        self.game.start()
        return self._obs(), self._info()

    def step(self, action: int):
        g = self.game
        assert g is not None and not g.done, "call reset() first"
        assert 0 <= action < len(g.decision.options), f"illegal action {action}"
        actor = g.decision.player
        g.choose(action)
        terminated = g.done
        rewards = {}
        reward = 0.0
        if terminated:
            totals = [s["total"] for s in g.scores]
            for i, total in enumerate(totals):
                if self.num_players == 1:
                    rewards[i] = total / 10.0
                else:
                    others = [t for j, t in enumerate(totals) if j != i]
                    rewards[i] = (total - sum(others) / len(others)) / 10.0
            reward = rewards[actor]
        info = self._info()
        info["rewards"] = rewards
        if terminated:
            info["scores"] = g.scores
            info["winners"] = g.winners()
        return self._obs(), reward, terminated, False, info

    def clone(self):
        """Independent copy of the env (including mid-decision game state),
        for search rollouts. Stepping the clone does not affect this env."""
        env = WingspanEnv(self.num_players, self.goal_side)
        env.game = self.game.clone() if self.game is not None else None
        return env

    def legal_actions(self):
        if self.game is None or self.game.done:
            return []
        return list(range(len(self.game.decision.options)))

    def action_mask(self):
        mask = np.zeros(MAX_ACTIONS, dtype=bool)
        mask[:len(self.legal_actions())] = True
        return mask

    def _info(self):
        g = self.game
        if g.done:
            return {"player": None, "options": [], "action_mask": self.action_mask()}
        # Payment decisions can approach this bound (501 options observed
        # in 5-player sampling); fail loudly rather than truncate the mask.
        assert len(g.decision.options) <= MAX_ACTIONS, \
            f"{len(g.decision.options)} options exceeds MAX_ACTIONS"
        return {"player": g.decision.player, "kind": g.decision.kind,
                "options": [o.label for o in g.decision.options],
                "action_mask": self.action_mask()}

    def _obs(self):
        g = self.game
        vec = np.zeros(OBS_SIZE, dtype=np.float32)
        if g.done:
            return vec
        me = g.decision.player
        p = g.players[me]
        i = 0
        # global (16)
        vec[i] = g.round / 4; i += 1
        for face in ("invertebrate", "seed", "fish", "fruit", "rodent", "invertebrate/seed"):
            vec[i] = g.feeder.count(face) / 5; i += 1
        vec[i] = len(g.deck) / 170; i += 1
        vec[i] = len(g.tray) / 3; i += 1
        for goal in g.goals:
            vec[i] = GOAL_INDEX[goal] / 16; i += 1
        vec[i] = 1.0 if self.goal_side == "green" else 0.0; i += 1
        vec[i] = self.num_players / 5; i += 1
        vec[i] = me / 5; i += 1
        # own food (5), hand one-hot (170), bonus one-hot (26)
        for f in FOODS:
            vec[i] = min(p.food[f], 10) / 10; i += 1
        for c in p.hand:
            vec[i + c] = 1.0
        i += 170
        for c in p.bonus:
            vec[i + c] = 1.0
        i += 26
        # tray (3*26)
        for slot in range(3):
            if slot < len(g.tray):
                vec[i:i + 26] = BIRD_FEATURES[g.tray[slot]]
            i += 26
        # own board (15*29)
        for h in HABITATS:
            for slot in range(5):
                if slot < len(p.board[h]):
                    pb = p.board[h][slot]
                    vec[i:i + 26] = BIRD_FEATURES[pb.bird_id]
                    vec[i + 26] = pb.eggs / 6
                    vec[i + 27] = min(pb.cached, 10) / 10
                    vec[i + 28] = min(pb.tucked, 10) / 10
                i += 29
        # opponents summary (4*24), clockwise from me
        for k in range(1, 5):
            if k < self.num_players:
                q = g.players[(me + k) % self.num_players]
                vec[i] = len(q.hand) / 15
                vec[i + 1] = len(q.bonus) / 5
                for j, f in enumerate(FOODS):
                    vec[i + 2 + j] = min(q.food[f], 10) / 10
                for j, h in enumerate(HABITATS):
                    vec[i + 7 + j] = len(q.board[h]) / 5
                    vec[i + 10 + j] = sum(pb.eggs for pb in q.board[h]) / 15
                vec[i + 13] = sum(pb.bird.points for _, _, pb in q.placed()) / 60
                vec[i + 14] = sum(pb.cached for _, _, pb in q.placed()) / 15
                vec[i + 15] = sum(pb.tucked for _, _, pb in q.placed()) / 15
                vec[i + 16] = q.goal_points / 20
            i += 24
        # decision kind one-hot (24)
        kind = g.decision.kind if g.decision.kind in DECISION_KINDS else "other"
        vec[i + DECISION_KINDS.index(kind)] = 1.0
        return vec

    def render(self):
        g = self.game
        lines = [f"round {g.round} feeder={g.feeder} tray={[BIRDS[c].name for c in g.tray]}"]
        for i, p in enumerate(g.players):
            board = {h: [pb.bird.name for pb in p.board[h]] for h in HABITATS}
            lines.append(f"P{i} food={dict(p.food)} hand={len(p.hand)} board={board}")
        if g.decision:
            lines.append(f"P{g.decision.player} to decide ({g.decision.kind}): "
                         + " | ".join(o.label for o in g.decision.options[:12]))
        return "\n".join(lines)
