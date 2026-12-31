"""Wingspan base-game engine: explicit, cloneable state machine.

The game state is plain data (players, deck, tray, feeder, RNG state) plus
an explicit stack of ``Frame`` objects. Each frame is one resumable rules
procedure (a turn, a habitat action, a bird power, ...) with a named
``stage`` and plain-data locals. A driver loop runs frames until one needs
a player decision, at which point ``Game.decision`` holds the legal options
and ``Game.choose(index)`` resumes play.

Because no Python generators or closures hold game state, ``Game.clone()``
can copy the whole state (including mid-power and mid-pink-response
continuations) cheaply, which is what MCTS / AlphaZero-style search needs.
Frame locals must therefore contain only plain data (ints, strings, tuples,
lists, dicts, sets, None) -- never ``PlacedBird``/``Player`` references;
birds are referenced by (player, habitat, index) coordinates and re-derived
each stage so cloning cannot break identity with the board. ``clone()``
raises if a frame local violates this.

Decision order, option order, auto-apply-single-option semantics, and RNG
call order match the original generator implementation exactly; see
RULES_NOTES.md for conventions where the printed rules leave ordering
ambiguous.
"""
from __future__ import annotations

import itertools
import random
import re
from collections import Counter
from dataclasses import dataclass, field

from .cards import BIRDS, BONUS_CARDS, FOODS, HABITATS

DIE_FACES = FOODS + ("invertebrate/seed",)
BENEFIT = {  # birds in row -> (base amount, conversion available)
    "forest": [(1, False), (1, True), (2, False), (2, True), (3, False), (3, True)],
    "grassland": [(2, False), (2, True), (3, False), (3, True), (4, False), (4, True)],
    "wetland": [(1, False), (1, True), (2, False), (2, True), (3, False), (3, True)],
}
EGG_COST_BY_COLUMN = [0, 1, 1, 2, 2]  # column index 0..4
CUBES_PER_ROUND = [8, 7, 6, 5]
GREEN_POINTS = {1: (4, 1, 0), 2: (5, 2, 1), 3: (6, 3, 2), 4: (7, 4, 3)}
GOAL_TILES = [
    ("birds_forest", "eggs_forest"), ("birds_grassland", "eggs_grassland"),
    ("birds_wetland", "eggs_wetland"), ("bowl_birds_egg", "eggs_bowl"),
    ("cavity_birds_egg", "eggs_cavity"), ("ground_birds_egg", "eggs_ground"),
    ("platform_birds_egg", "eggs_platform"), ("egg_sets", "total_birds"),
]


@dataclass
class Option:
    label: str
    data: object = None


@dataclass
class Decision:
    player: int
    kind: str
    options: list[Option]
    prompt: str = ""


@dataclass
class PlacedBird:
    bird_id: int
    eggs: int = 0
    cached: int = 0
    tucked: int = 0

    @property
    def bird(self):
        return BIRDS[self.bird_id]

    def clone(self):
        return PlacedBird(self.bird_id, self.eggs, self.cached, self.tucked)


@dataclass
class Player:
    hand: list[int] = field(default_factory=list)
    bonus: list[int] = field(default_factory=list)
    food: Counter = field(default_factory=Counter)
    board: dict = field(default_factory=lambda: {h: [] for h in HABITATS})
    goal_points: int = 0
    pink_used: set = field(default_factory=set)  # (habitat, index) used since own last turn

    def placed(self):
        for h in HABITATS:
            for i, pb in enumerate(self.board[h]):
                yield h, i, pb

    def total_eggs(self):
        return sum(pb.eggs for _, _, pb in self.placed())

    def clone(self):
        return Player(
            hand=list(self.hand),
            bonus=list(self.bonus),
            food=Counter(self.food),
            board={h: [pb.clone() for pb in self.board[h]] for h in HABITATS},
            goal_points=self.goal_points,
            pink_used=set(self.pink_used),
        )


_PLAIN_SCALARS = (int, float, str, bool, type(None))


def _copy_plain(value):
    """Deep-copy plain data; raise on anything else (identity-bearing
    objects must never live in frame locals -- see module docstring)."""
    if isinstance(value, _PLAIN_SCALARS):
        return value
    if isinstance(value, list):
        return [_copy_plain(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_copy_plain(v) for v in value)
    if isinstance(value, dict):
        return {k: _copy_plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return type(value)(_copy_plain(v) for v in value)
    if isinstance(value, Counter):
        return Counter(value)
    raise TypeError(
        f"frame local of type {type(value).__name__} is not plain data; "
        "store coordinates/ids instead of object references")


class Frame:
    """One resumable rules procedure: kind + stage + plain-data locals."""

    def __init__(self, kind, **locals_):
        self.kind = kind
        self.stage = "start"
        self.__dict__.update(locals_)

    def clone(self):
        fr = object.__new__(Frame)
        fr.__dict__ = {k: _copy_plain(v) for k, v in self.__dict__.items()}
        return fr

    def __repr__(self):
        return f"Frame({self.kind!r}, stage={self.stage!r})"


class _Need:
    """Frame result: pause for a player decision."""
    __slots__ = ("decision",)

    def __init__(self, decision):
        self.decision = decision


class _Call:
    """Frame result: push a child frame; resume with its return value."""
    __slots__ = ("frame",)

    def __init__(self, frame):
        self.frame = frame


class _Done:
    """Frame result: pop, delivering ``value`` to the parent frame."""
    __slots__ = ("value",)

    def __init__(self, value=None):
        self.value = value


class _Immediate:
    """_decide result: single option auto-applied, no pause."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


class Game:
    def __init__(self, num_players=2, seed=None, goal_side="green"):
        assert 1 <= num_players <= 5
        assert goal_side in ("green", "blue")
        self.num_players = num_players
        self.goal_side = goal_side
        self.rng = random.Random(seed)
        self.players = [Player() for _ in range(num_players)]
        self.deck: list[int] = []
        self.discard: list[int] = []
        self.tray: list[int] = []
        self.bonus_deck: list[int] = []
        self.bonus_discard: list[int] = []
        self.feeder: list[str] = []
        self.goals: list[str] = []
        self.round = 0
        self.first_player = 0
        self.current_player = 0
        self.done = False
        self.scores: list[dict] | None = None
        self.log: list[str] = []
        self._events: list[tuple] = []  # pink-power trigger events this turn
        self._discard_at_end = 0
        self.decision: Decision | None = None
        self._stack: list[Frame] = []
        self._started = False
        self._result = None  # return value of the bottom frame, when it ends

    # ---------- public driving API ----------
    def start(self):
        assert not self._started, "game already started"
        self._started = True
        self._stack = [Frame("run")]
        self._advance(None)
        return self.decision

    def choose(self, index: int):
        assert self.decision is not None, "game is over"
        assert 0 <= index < len(self.decision.options), f"illegal choice {index}"
        self._advance(self.decision.options[index].data)
        return self.decision

    def clone(self):
        """Independent deep copy of the full game state, including the
        continuation stack and RNG state. Safe to step/mutate either copy.
        Note this is a perfect-information clone: deck order and hidden
        hands are copied as-is (see README for determinization caveats)."""
        g = object.__new__(Game)
        g.num_players = self.num_players
        g.goal_side = self.goal_side
        g.rng = random.Random(0)  # placeholder seed; state overwritten next
        g.rng.setstate(self.rng.getstate())
        g.players = [p.clone() for p in self.players]
        g.deck = list(self.deck)
        g.discard = list(self.discard)
        g.tray = list(self.tray)
        g.bonus_deck = list(self.bonus_deck)
        g.bonus_discard = list(self.bonus_discard)
        g.feeder = list(self.feeder)
        g.goals = list(self.goals)
        g.round = self.round
        g.first_player = self.first_player
        g.current_player = self.current_player
        g.done = self.done
        g.scores = [dict(s) for s in self.scores] if self.scores else None
        g.log = list(self.log)
        g._events = list(self._events)
        g._discard_at_end = self._discard_at_end
        # Option data is immutable plain data (tuples/ints/str/bool/None),
        # so options can share it; copy the containers only.
        g.decision = (Decision(self.decision.player, self.decision.kind,
                               [Option(o.label, o.data)
                                for o in self.decision.options],
                               self.decision.prompt)
                      if self.decision else None)
        g._stack = [fr.clone() for fr in self._stack]
        g._started = self._started
        g._result = _copy_plain(self._result)
        return g

    # ---------- driver ----------
    def _advance(self, value):
        while self._stack:
            fr = self._stack[-1]
            result = self._dispatch(fr, value)
            value = None
            if isinstance(result, _Need):
                self.decision = result.decision
                return
            if isinstance(result, _Call):
                self._stack.append(result.frame)
                continue
            if isinstance(result, _Done):
                self._stack.pop()
                value = result.value
                if not self._stack:
                    self.decision = None
                    self._result = value
                    if fr.kind == "run":
                        self.done = True
                    return
                continue
            raise TypeError(f"frame {fr.kind} returned {result!r}")
        self.decision = None

    def _dispatch(self, fr, value):
        handler = _FRAME_HANDLERS.get(fr.kind)
        if handler is None:
            raise ValueError(f"unknown frame kind {fr.kind!r}")
        return handler(self, fr, value)

    def _drive(self, frame):
        """Test/internal helper: replace the stack with a single frame and
        run it to its first decision (or completion). Returns the pending
        Decision or None; the frame's return value lands in ``_result``.
        This abandons any game in progress -- do not use during real play."""
        self._stack = [frame]
        self._advance(None)
        return self.decision

    def _decide(self, player, kind, options, prompt=""):
        """Decision point; auto-apply when only one option (except turn
        actions), exactly as the generator version did."""
        if len(options) == 1 and kind != "action":
            return _Immediate(options[0].data)
        return _Need(Decision(player, kind, options, prompt))

    # ---------- setup / main loop ----------
    def _f_run(self, fr, value):
        while True:
            if fr.stage == "start":
                rng = self.rng
                self.deck = [b.id for b in BIRDS]
                rng.shuffle(self.deck)
                self.tray = [self._draw_deck() for _ in range(3)]
                self.bonus_deck = [c.id for c in BONUS_CARDS]
                rng.shuffle(self.bonus_deck)
                tiles = rng.sample(GOAL_TILES, 4)
                self.goals = [t[rng.randrange(2)] for t in tiles]
                self.feeder = [rng.choice(DIE_FACES) for _ in range(5)]
                self.first_player = rng.randrange(self.num_players)
                for p in self.players:
                    p.hand = [self._draw_deck() for _ in range(5)]
                    p.bonus = [self.bonus_deck.pop(), self.bonus_deck.pop()]
                    p.food = Counter({f: 1 for f in FOODS})
                # setup choices (simultaneous in print; sequential here)
                fr.k = 0
                fr.stage = "setup"
                continue
            if fr.stage == "setup":
                if fr.k >= self.num_players:
                    fr.rnd = 1
                    fr.cube = 0
                    fr.k = 0
                    self.round = 1
                    fr.stage = "turns"
                    continue
                pi = (self.first_player + fr.k) % self.num_players
                fr.k += 1
                return _Call(Frame("setup_player", pi=pi))
            if fr.stage == "turns":
                if fr.rnd > 4:
                    self.scores = [self._final_score(pi)
                                   for pi in range(self.num_players)]
                    return _Done()
                if fr.cube >= CUBES_PER_ROUND[fr.rnd - 1]:
                    self._score_round_goal(fr.rnd)
                    self.discard.extend(self.tray)
                    self.tray = [self._draw_deck() for _ in range(3)]
                    self.first_player = (self.first_player + 1) % self.num_players
                    fr.rnd += 1
                    fr.cube = 0
                    fr.k = 0
                    if fr.rnd <= 4:
                        self.round = fr.rnd
                    continue
                if fr.k >= self.num_players:
                    fr.cube += 1
                    fr.k = 0
                    continue
                pi = (self.first_player + fr.k) % self.num_players
                fr.k += 1
                return _Call(Frame("take_turn", pi=pi))
            raise ValueError(fr.stage)

    def _f_setup_player(self, fr, value):
        p = self.players[fr.pi]
        while True:
            if fr.stage == "start":
                r = self._decide(fr.pi, "setup_bonus",
                                 [Option(f"keep bonus {BONUS_CARDS[c].name}", c)
                                  for c in p.bonus])
                fr.stage = "bonus_chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "bonus_chosen":
                keep = value
                self.bonus_discard.extend(c for c in p.bonus if c != keep)
                p.bonus = [keep]
                options = []
                for r in range(6):
                    for keep_cards in itertools.combinations(p.hand, r):
                        for discard_food in itertools.combinations(FOODS, r):
                            label = ("keep [" + ", ".join(
                                BIRDS[c].name for c in keep_cards) +
                                "] discard food [" + ", ".join(discard_food) + "]")
                            options.append(Option(label, (keep_cards, discard_food)))
                r = self._decide(fr.pi, "setup_keep", options)
                fr.stage = "keep_chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "keep_chosen":
                keep_cards, discard_food = value
                self.discard.extend(c for c in p.hand if c not in keep_cards)
                p.hand = list(keep_cards)
                for f in discard_food:
                    p.food[f] -= 1
                return _Done()
            raise ValueError(fr.stage)

    # ---------- deck / feeder primitives ----------
    def _draw_deck(self):
        if not self.deck:
            self.deck, self.discard = self.discard, []
            self.rng.shuffle(self.deck)
        return self.deck.pop()

    def _reroll_feeder(self):
        self.feeder = [self.rng.choice(DIE_FACES) for _ in range(5)]

    def _take_die(self, face):
        self.feeder.remove(face)
        if not self.feeder:
            self._reroll_feeder()

    def _all_same_face(self):
        return len(set(self.feeder)) == 1

    # ---------- turn ----------
    def _f_take_turn(self, fr, value):
        pi = fr.pi
        p = self.players[pi]
        while True:
            if fr.stage == "start":
                self.current_player = pi
                p.pink_used.clear()
                self._events = []
                self._discard_at_end = 0
                options = []
                for card in p.hand:
                    bird = BIRDS[card]
                    for h in bird.habitats:
                        if len(p.board[h]) < 5 and self._can_afford(pi, bird, h):
                            options.append(Option(f"play {bird.name} in {h}",
                                                  ("play", card, h)))
                options += [Option("gain food (forest)", ("forest",)),
                            Option("lay eggs (grassland)", ("grassland",)),
                            Option("draw cards (wetland)", ("wetland",))]
                r = self._decide(pi, "action", options)
                fr.stage = "action_chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "action_chosen":
                action = value
                fr.stage = "after_action"
                if action[0] == "play":
                    return _Call(Frame("play_bird", pi=pi, card=action[1],
                                       habitat=action[2]))
                return _Call(Frame("habitat_action", pi=pi, habitat=action[0]))
            if fr.stage == "after_action":
                # end-of-turn discards from powers
                if self._discard_at_end > 0 and p.hand:
                    self._discard_at_end -= 1
                    r = self._decide(pi, "discard_card",
                                     [Option(f"discard {BIRDS[c].name}", c)
                                      for c in p.hand])
                    fr.stage = "discard_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                self._discard_at_end = 0
                # any remaining pink triggers (e.g. bird played), then refill
                fr.stage = "after_pink"
                return _Call(Frame("resolve_pink", active=pi))
            if fr.stage == "discard_chosen":
                p.hand.remove(value)
                self.discard.append(value)
                fr.stage = "after_action"
                continue
            if fr.stage == "after_pink":
                while len(self.tray) < 3:
                    self.tray.append(self._draw_deck())
                return _Done()
            raise ValueError(fr.stage)

    def _f_habitat_action(self, fr, value):
        pi, habitat = fr.pi, fr.habitat
        p = self.players[pi]
        while True:
            if fr.stage == "start":
                n_birds = len(p.board[habitat])
                fr.amount, fr.conversion = BENEFIT[habitat][n_birds]
                fr.i = 0
                if habitat == "grassland":
                    self._events.append(("lay_eggs", pi))
                fr.stage = "benefit"
                continue
            if fr.stage == "benefit":
                if habitat == "forest":
                    if fr.i < fr.amount:
                        fr.i += 1
                        return _Call(Frame("gain_die", pi=pi))
                    if fr.conversion and p.hand:
                        r = self._decide(pi, "conversion", [
                            Option("discard a card for +1 food", True),
                            Option("skip conversion", False)])
                        fr.stage = "conversion_chosen"
                        if isinstance(r, _Need):
                            return r
                        value = r.value
                        continue
                    fr.stage = "pink"
                    continue
                if habitat == "grassland":
                    fr.stage = "after_benefit"
                    return _Call(Frame("lay_eggs", pi=pi, amount=fr.amount))
                # wetland
                if fr.i < fr.amount:
                    fr.i += 1
                    return _Call(Frame("draw_card_choice", pi=pi))
                if fr.conversion and p.total_eggs() > 0:
                    r = self._decide(pi, "conversion", [
                        Option("discard 1 egg for +1 card", True),
                        Option("skip conversion", False)])
                    fr.stage = "conversion_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                fr.stage = "pink"
                continue
            if fr.stage == "after_benefit":  # grassland base benefit done
                if fr.conversion and sum(p.food.values()) > 0:
                    r = self._decide(pi, "conversion", [
                        Option("pay 1 food for +1 egg", True),
                        Option("skip conversion", False)])
                    fr.stage = "conversion_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                fr.stage = "pink"
                continue
            if fr.stage == "conversion_chosen":
                if not value:
                    fr.stage = "pink"
                    continue
                if habitat == "forest":
                    r = self._decide(pi, "discard_card",
                                     [Option(f"discard {BIRDS[c].name}", c)
                                      for c in p.hand])
                    fr.stage = "conversion_card_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                if habitat == "grassland":
                    r = self._decide(pi, "pay_food",
                                     [Option(f"pay {f}", f) for f in FOODS
                                      if p.food[f] > 0])
                    fr.stage = "conversion_food_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                # wetland: discard an egg, then draw
                fr.stage = "conversion_egg_discarded"
                return _Call(Frame("discard_egg", pi=pi, exclude=None))
            if fr.stage == "conversion_card_chosen":
                p.hand.remove(value)
                self.discard.append(value)
                fr.stage = "pink"
                return _Call(Frame("gain_die", pi=pi))
            if fr.stage == "conversion_food_chosen":
                p.food[value] -= 1
                fr.stage = "pink"
                return _Call(Frame("lay_eggs", pi=pi, amount=1))
            if fr.stage == "conversion_egg_discarded":
                fr.stage = "pink"
                return _Call(Frame("draw_card_choice", pi=pi))
            if fr.stage == "pink":
                # pink powers from the base action resolve before brown sweep
                fr.stage = "brown"
                return _Call(Frame("resolve_pink", active=pi))
            if fr.stage == "brown":
                fr.stage = "done"
                return _Call(Frame("activate_row", pi=pi, habitat=habitat))
            if fr.stage == "done":
                return _Done()
            raise ValueError(fr.stage)

    def _f_activate_row(self, fr, value):
        while True:
            if fr.stage == "start":
                fr.idx = len(self.players[fr.pi].board[fr.habitat]) - 1
                fr.stage = "next"
                continue
            if fr.stage == "next":
                row = self.players[fr.pi].board[fr.habitat]
                if fr.idx < 0:
                    return _Done()
                if fr.idx >= len(row):
                    fr.idx -= 1  # a bird moved out of this row
                    continue
                if row[fr.idx].bird.power_color == "brown":
                    fr.stage = "after_power"
                    return _Call(Frame("maybe_power", pi=fr.pi,
                                       habitat=fr.habitat, idx=fr.idx,
                                       bird_id=row[fr.idx].bird_id))
                fr.idx -= 1
                continue
            if fr.stage == "after_power":
                fr.stage = "after_pink"
                return _Call(Frame("resolve_pink", active=fr.pi))
            if fr.stage == "after_pink":
                fr.idx -= 1
                fr.stage = "next"
                continue
            raise ValueError(fr.stage)

    # ---------- basic gains ----------
    def _f_gain_die(self, fr, value):
        """Gain 1 food from the birdfeeder, choosing the die (reroll option).
        Returns the food gained."""
        while True:
            if fr.stage == "start":
                options = []
                for face in sorted(set(self.feeder)):
                    if face == "invertebrate/seed":
                        options.append(Option("take die as invertebrate",
                                              (face, "invertebrate")))
                        options.append(Option("take die as seed", (face, "seed")))
                    else:
                        options.append(Option(f"take {face} die", (face, face)))
                if self._all_same_face():
                    options.append(Option("reroll all dice first", ("reroll", None)))
                r = self._decide(fr.pi, "gain_die", options)
                fr.stage = "chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "chosen":
                face, food = value
                if face == "reroll":
                    self._reroll_feeder()
                    fr.stage = "start"
                    continue
                self._take_die(face)
                self.players[fr.pi].food[food] += 1
                if food == "rodent":
                    self._events.append(("gain_rodent", fr.pi))
                return _Done(food)
            raise ValueError(fr.stage)

    def _f_gain_specific(self, fr, value):
        """Gain 1 of fr.foods from feeder if available; optionally cache it
        on the bird at fr.cache_on=(habitat, idx). Returns food or None."""
        while True:
            if fr.stage == "start":
                available = [f for f in fr.foods
                             if f in self.feeder
                             or (f in ("invertebrate", "seed")
                                 and "invertebrate/seed" in self.feeder)]
                options = [Option(f"take {f} from birdfeeder", f) for f in available]
                if self._all_same_face():
                    options.append(Option("reroll all dice first", "reroll"))
                options.append(Option("decline", None))
                r = self._decide(fr.pi, "gain_feeder_specific", options)
                fr.stage = "chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "chosen":
                if value == "reroll":
                    self._reroll_feeder()
                    fr.stage = "start"
                    continue
                if value is None:
                    return _Done(None)
                fr.choice = value
                face = value if value in self.feeder else "invertebrate/seed"
                self._take_die(face)
                if fr.cache_on is not None:
                    r = self._decide(fr.pi, "cache_choice", [
                        Option("cache it on this bird", True),
                        Option("keep as food", False)])
                    fr.stage = "cache_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                self.players[fr.pi].food[fr.choice] += 1
                return _Done(fr.choice)
            if fr.stage == "cache_chosen":
                if value:
                    habitat, idx = fr.cache_on
                    self.players[fr.pi].board[habitat][idx].cached += 1
                else:
                    self.players[fr.pi].food[fr.choice] += 1
                return _Done(fr.choice)
            raise ValueError(fr.stage)

    def _f_lay_eggs(self, fr, value):
        p = self.players[fr.pi]
        while True:
            if fr.stage == "start":
                fr.left = fr.amount
                fr.stage = "next"
                continue
            if fr.stage == "next":
                if fr.left <= 0:
                    return _Done()
                targets = [(h, i) for h, i, pb in p.placed()
                           if pb.eggs < pb.bird.egg_limit]
                if not targets:
                    return _Done()
                options = [Option(f"lay egg on {p.board[h][i].bird.name} ({h})",
                                  (h, i)) for h, i in targets]
                options.append(Option("lose remaining eggs", None))
                r = self._decide(fr.pi, "lay_egg", options)
                fr.stage = "chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "chosen":
                if value is None:
                    return _Done()
                h, i = value
                p.board[h][i].eggs += 1
                fr.left -= 1
                fr.stage = "next"
                continue
            raise ValueError(fr.stage)

    def _f_draw_card_choice(self, fr, value):
        p = self.players[fr.pi]
        while True:
            if fr.stage == "start":
                options = [Option(f"take {BIRDS[c].name} from tray", ("tray", i))
                           for i, c in enumerate(self.tray)]
                options.append(Option("draw from deck", ("deck", None)))
                r = self._decide(fr.pi, "draw_card", options)
                fr.stage = "chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "chosen":
                kind, i = value
                card = self.tray.pop(i) if kind == "tray" else self._draw_deck()
                p.hand.append(card)
                return _Done(card)
            raise ValueError(fr.stage)

    def _f_discard_egg(self, fr, value):
        p = self.players[fr.pi]
        while True:
            if fr.stage == "start":
                targets = [(h, i) for h, i, pb in p.placed()
                           if pb.eggs > 0 and (h, i) != fr.exclude]
                if not targets:
                    return _Done(False)
                r = self._decide(fr.pi, "discard_egg",
                                 [Option(f"discard egg from "
                                         f"{p.board[h][i].bird.name} ({h})", (h, i))
                                  for h, i in targets])
                fr.stage = "chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "chosen":
                h, i = value
                p.board[h][i].eggs -= 1
                return _Done(True)
            raise ValueError(fr.stage)

    # ---------- playing birds / payment ----------
    def _food_payment_plans(self, pi, bird):
        """All distinct food-token multisets that pay bird's cost (incl.
        2-for-1), as a tuple of sorted tuples in FOODS order. Cached: this enumeration
        dominated step cost, and plans depend only on (bird, food counts).
        Counts are capped at 6 -- a bird costs at most 3 icons, so no plan
        ever pays more than 6 tokens of one type."""
        p = self.players[pi]
        key = (bird.id, tuple(min(p.food[f], 6) for f in FOODS))
        cached = _FOOD_PLAN_CACHE.get(key)
        if cached is not None:
            return cached
        icons = []
        cost = bird.food_cost
        if "slash" in cost:
            icons.append(tuple(cost["slash"]))
        for f in FOODS:
            icons += [(f,)] * cost.get(f, 0)
        icons += [tuple(FOODS)] * cost.get("wild", 0)
        plans = set()

        def rec(i, remaining, paid):
            if i == len(icons):
                plans.add(tuple(paid[f] for f in FOODS))
                return
            for f in icons[i]:  # pay 1 matching token
                if remaining[f] > 0:
                    remaining[f] -= 1; paid[f] += 1
                    rec(i + 1, remaining, paid)
                    remaining[f] += 1; paid[f] -= 1
            # pay any 2 tokens as this icon (2-for-1, playing a bird only)
            for a, b in itertools.combinations_with_replacement(FOODS, 2):
                need = Counter([a, b])
                if all(remaining[f] >= need[f] for f in need):
                    for f in need: remaining[f] -= need[f]; paid[f] += need[f]
                    rec(i + 1, remaining, paid)
                    for f in need: remaining[f] += need[f]; paid[f] -= need[f]

        rec(0, Counter({f: p.food[f] for f in FOODS}), Counter())
        result = tuple(sorted(plans))
        if len(_FOOD_PLAN_CACHE) > 20000:  # bound memory in long training runs
            _FOOD_PLAN_CACHE.clear()
        _FOOD_PLAN_CACHE[key] = result
        return result

    def _egg_payment_plans(self, pi, amount):
        p = self.players[pi]
        spots = [(h, i, pb.eggs) for h, i, pb in p.placed() if pb.eggs > 0]
        plans = []

        def rec(j, left, chosen):
            if left == 0:
                plans.append(tuple(chosen)); return
            if j == len(spots):
                return
            h, i, eggs = spots[j]
            for take in range(min(eggs, left) + 1):
                rec(j + 1, left - take, chosen + ([(h, i, take)] if take else []))

        rec(0, amount, [])
        return plans

    def _can_afford(self, pi, bird, habitat):
        egg_cost = EGG_COST_BY_COLUMN[len(self.players[pi].board[habitat])]
        return (bool(self._food_payment_plans(pi, bird))
                and self.players[pi].total_eggs() >= egg_cost)

    def _f_play_bird(self, fr, value):
        pi, card, habitat = fr.pi, fr.card, fr.habitat
        p = self.players[pi]
        bird = BIRDS[card]
        while True:
            if fr.stage == "start":
                egg_cost = EGG_COST_BY_COLUMN[len(p.board[habitat])]
                food_plans = self._food_payment_plans(pi, bird)
                egg_plans = self._egg_payment_plans(pi, egg_cost)
                options = []
                for fp in food_plans:
                    for ep in egg_plans:
                        fl = ", ".join(f"{n} {f}" for f, n in zip(FOODS, fp)
                                       if n) or "no food"
                        el = ", ".join(
                            f"{n} egg from {p.board[h][i].bird.name}"
                            for h, i, n in ep) or "no eggs"
                        options.append(Option(f"pay {fl}; {el}", (fp, ep)))
                r = self._decide(pi, "payment", options)
                fr.stage = "payment_chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "payment_chosen":
                fp, ep = value
                for f, n in zip(FOODS, fp):
                    p.food[f] -= n
                for h, i, n in ep:
                    p.board[h][i].eggs -= n
                p.hand.remove(card)
                p.board[habitat].append(PlacedBird(card))
                self._events.append(("play_bird", pi, habitat))
                if bird.power_color == "white":
                    fr.stage = "done"
                    return _Call(Frame("maybe_power", pi=pi, habitat=habitat,
                                       idx=len(p.board[habitat]) - 1,
                                       bird_id=card))
                return _Done()
            if fr.stage == "done":
                return _Done()
            raise ValueError(fr.stage)

    # ---------- powers ----------
    def _f_maybe_power(self, fr, value):
        while True:
            if fr.stage == "start":
                # Derive only here: the power may move the bird out of the
                # row, so coordinates are stale by the "done" stage.
                pb = self.players[fr.pi].board[fr.habitat][fr.idx]
                assert getattr(fr, "bird_id", None) in (None, pb.bird_id), \
                    "power frame coordinates no longer point at its bird"
                r = self._decide(fr.pi, "power", [
                    Option(f"use {pb.bird.name} power", True),
                    Option(f"skip {pb.bird.name} power", False)])
                fr.stage = "chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "chosen":
                if value:
                    fr.stage = "done"
                    return _Call(Frame("execute_power", pi=fr.pi,
                                       habitat=fr.habitat, idx=fr.idx,
                                       bird_id=getattr(fr, "bird_id", None)))
                return _Done()
            if fr.stage == "done":
                return _Done()
            raise ValueError(fr.stage)

    def _f_execute_power(self, fr, value):
        """Dispatch on the bird's mechanical power summary. Returns True if
        a predator power succeeded (for pink triggers), else False.
        The bird is re-derived from (pi, habitat, idx) each stage; branches
        that move/play birds return immediately afterwards, so coordinates
        stay valid for the life of the frame."""
        pi, habitat, idx = fr.pi, fr.habitat, fr.idx
        p = self.players[pi]
        while True:
            # May be None/out-of-range in late stages if a repeated power
            # moved birds; only stages that need the bird use it, and by
            # then it has not moved (move/additional branches return at
            # once). t is only read in start/tuck stages.
            row = p.board[habitat]
            pb = row[idx] if idx < len(row) else None
            t = pb.bird.power_text or "" if pb is not None else ""
            if fr.stage == "start":
                assert getattr(fr, "bird_id", None) in (None, pb.bird_id), \
                    "power frame coordinates no longer point at its bird"
                # bonus cards
                if t.startswith("Draw 2 new bonus cards"):
                    fr.drawn = []
                    for _ in range(2):
                        if not self.bonus_deck:
                            self.bonus_deck, self.bonus_discard = \
                                self.bonus_discard, []
                            self.rng.shuffle(self.bonus_deck)
                        fr.drawn.append(self.bonus_deck.pop())
                    r = self._decide(pi, "bonus_keep",
                                     [Option(f"keep {BONUS_CARDS[c].name}", c)
                                      for c in fr.drawn])
                    fr.stage = "bonus_keep_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                # play an additional bird
                m = re.match(r"Play an additional bird in "
                             r"(?:your \[(forest|grassland|wetland)\]"
                             r"|this bird's habitat)", t)
                if m:
                    fr.dest = m.group(1) or habitat
                    options = [Option(f"play {BIRDS[c].name} in {fr.dest}", c)
                               for c in p.hand
                               if fr.dest in BIRDS[c].habitats
                               and len(p.board[fr.dest]) < 5
                               and self._can_afford(pi, BIRDS[c], fr.dest)]
                    options.append(Option("play no additional bird", None))
                    r = self._decide(pi, "additional_bird", options)
                    fr.stage = "additional_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                # move self
                if t.startswith("If this bird is to the right"):
                    if idx != len(p.board[habitat]) - 1:
                        return _Done(False)
                    dests = [h for h in pb.bird.habitats
                             if h != habitat and len(p.board[h]) < 5]
                    if not dests:
                        return _Done(False)
                    r = self._decide(pi, "move_bird",
                                     [Option(f"move to {h}", h) for h in dests]
                                     + [Option("stay", None)])
                    fr.stage = "move_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                # repeat powers
                if t.startswith("Repeat a brown power"):
                    targets = [i for i, b in enumerate(p.board[habitat])
                               if i != idx and b.bird.power_color == "brown"]
                    if not targets:
                        return _Done(False)
                    r = self._decide(pi, "repeat",
                                     [Option(f"repeat {p.board[habitat][i].bird.name}", i)
                                      for i in targets]
                                     + [Option("repeat nothing", None)])
                    fr.stage = "repeat_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                if t.startswith("Repeat 1 [predator] power"):
                    targets = [i for i, b in enumerate(p.board[habitat])
                               if i != idx and b.bird.predator]
                    if not targets:
                        return _Done(False)
                    r = self._decide(pi, "repeat",
                                     [Option(f"repeat {p.board[habitat][i].bird.name}", i)
                                      for i in targets]
                                     + [Option("repeat nothing", None)])
                    fr.stage = "repeat_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                # predator: hunt by wingspan
                m = re.match(r"Look at a \[card\] from the deck\. "
                             r"If less than (\d+)cm", t)
                if m:
                    card = self._draw_deck()
                    if BIRDS[card].wingspan < int(m.group(1)):
                        pb.tucked += 1
                        self._events.append(("predator_success", pi))
                        return _Done(True)
                    self.discard.append(card)
                    return _Done(False)
                # predator: roll dice not in feeder
                m = re.match(r"Roll all dice not in birdfeeder\. "
                             r"If any are \[(rodent|fish)\]", t)
                if m:
                    n_out = 5 - len(self.feeder)
                    rolls = [self.rng.choice(DIE_FACES) for _ in range(n_out)]
                    if m.group(1) in rolls:
                        pb.cached += 1
                        self._events.append(("predator_success", pi))
                        return _Done(True)
                    return _Done(False)
                # cache from supply
                m = re.match(r"Cache 1 \[(seed|fish|fruit|invertebrate|rodent)\] "
                             r"from the supply", t)
                if m:
                    pb.cached += 1
                    return _Done(False)
                # gain from feeder, maybe cache
                m = re.match(r"Gain 1 \[(seed|invertebrate|fruit|fish|rodent)\]"
                             r"(?: or \[(seed|fruit|invertebrate)\])? "
                             r"from the birdfeeder, if available"
                             r"(\. You may cache it on this bird)?", t)
                if m:
                    foods = tuple(g for g in m.groups()[:2] if g)
                    fr.stage = "done_false"
                    return _Call(Frame(
                        "gain_specific", pi=pi, foods=foods,
                        cache_on=(habitat, idx) if m.group(3) else None))
                # gain all of a food in feeder (white)
                m = re.match(r"Gain all \[(fish|invertebrate)\] "
                             r"that are in the birdfeeder", t)
                if m:
                    food = m.group(1)
                    faces = [f for f in self.feeder
                             if f == food or (food == "invertebrate"
                                              and f == "invertebrate/seed")]
                    for f in faces:
                        self._take_die(f)
                        p.food[food] += 1
                    return _Done(False)
                # gain from supply (self / all players)
                m = re.match(r"(All players gain|Gain) (\d) "
                             r"\[(invertebrate|seed|fish|fruit|rodent)\] "
                             r"from the supply", t)
                if m:
                    targets = (range(self.num_players)
                               if m.group(1).startswith("All") else [pi])
                    for q in targets:
                        self.players[q].food[m.group(3)] += int(m.group(2))
                    return _Done(False)
                # trade food
                if t.startswith("Trade 1 [wild]"):
                    if sum(p.food.values()) == 0:
                        return _Done(False)
                    r = self._decide(pi, "trade",
                                     [Option(f"trade {a} for {b}", (a, b))
                                      for a in FOODS if p.food[a] > 0
                                      for b in FOODS if b != a]
                                     + [Option("no trade", (None, None))])
                    fr.stage = "trade_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                # egg-eaters (crows/ravens)
                m = re.match(r"Discard 1 \[egg\] from any of your other birds "
                             r"to gain (\d) \[wild\]", t)
                if m:
                    fr.left = int(m.group(1))
                    fr.stage = "egg_eater_discarded"
                    return _Call(Frame("discard_egg", pi=pi,
                                       exclude=(habitat, idx)))
                # discard egg to draw
                if t.startswith("Discard 1 [egg] to draw 2"):
                    fr.left = 2
                    fr.stage = "discard_egg_draw_discarded"
                    return _Call(Frame("discard_egg", pi=pi, exclude=None))
                # discard food to tuck 2 from deck
                m = re.match(r"Discard 1 \[(seed|fish)\] to tuck 2", t)
                if m:
                    if p.food[m.group(1)] > 0:
                        p.food[m.group(1)] -= 1
                        for _ in range(2):
                            self._draw_deck()
                            pb.tucked += 1
                    return _Done(False)
                # tuck from hand, then effect
                if t.startswith("Tuck 1 [card] from your hand"):
                    if not p.hand:
                        return _Done(False)
                    r = self._decide(pi, "tuck_card",
                                     [Option(f"tuck {BIRDS[c].name}", c)
                                      for c in p.hand]
                                     + [Option("tuck nothing", None)])
                    fr.stage = "tuck_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                # lay eggs: any bird / this bird / each nest / all players
                if t.startswith("Lay 1 [egg] on any bird"):
                    fr.stage = "done_false"
                    return _Call(Frame("lay_eggs", pi=pi, amount=1))
                if t.startswith("Lay 1 [egg] on this bird"):
                    if pb.eggs < pb.bird.egg_limit:
                        pb.eggs += 1
                    return _Done(False)
                m = re.match(r"Lay 1 \[egg\] on each of your birds with a "
                             r"\[(cavity|ground|platform|bowl)\] nest", t)
                if m:
                    for _, _, b in p.placed():
                        if b.bird.nest in (m.group(1), "wild") \
                                and b.eggs < b.bird.egg_limit:
                            b.eggs += 1
                    return _Done(False)
                m = re.match(r"All players lay 1 \[egg\] on any 1 "
                             r"\[(bowl|cavity|ground)\] bird", t)
                if m:
                    fr.nest = m.group(1)
                    fr.k = 0
                    fr.stage = "all_lay_next"
                    continue
                # draw cards (self), maybe discard at end of turn
                m = re.match(r"Draw (\d) \[card\]"
                             r"(\. If you do, discard 1 \[card\] from your hand "
                             r"at the end of your turn)?", t)
                if m:
                    fr.left = int(m.group(1))
                    fr.discard_flag = bool(m.group(2))
                    fr.stage = "draw_next"
                    continue
                if t.startswith("All players draw 1 [card] from the deck"):
                    for q in range(self.num_players):
                        self.players[q].hand.append(self._draw_deck())
                    return _Done(False)
                # fewest-birds powers
                m = re.match(r"Player\(s\) with the fewest birds in their "
                             r"\[(wetland|forest)\] "
                             r"(draw 1 \[card\]|gain 1 \[die\] from birdfeeder)", t)
                if m:
                    fr.counts = [len(self.players[q].board[m.group(1)])
                                 for q in range(self.num_players)]
                    fr.fewest = min(fr.counts)
                    fr.mode = "draw" if m.group(2).startswith("draw") else "die"
                    fr.k = 0
                    fr.stage = "fewest_next"
                    continue
                # each player gains a die, starting player of choice
                if t.startswith("Each player gains 1 [die]"):
                    r = self._decide(pi, "choose_player",
                                     [Option(f"start with player {q}", q)
                                      for q in range(self.num_players)])
                    fr.stage = "each_die_start_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                # oystercatcher draft
                if t.startswith("Draw [card] equal to the number of players"):
                    fr.pool = [self._draw_deck()
                               for _ in range(self.num_players + 1)]
                    fr.k = 0
                    fr.stage = "draft_next"
                    continue
                raise NotImplementedError(
                    f"unimplemented power: {pb.bird.name}: {t}")
            if fr.stage == "bonus_keep_chosen":
                p.bonus.append(value)
                self.bonus_discard.extend(c for c in fr.drawn if c != value)
                return _Done(False)
            if fr.stage == "additional_chosen":
                if value is not None:
                    fr.stage = "done_false"
                    return _Call(Frame("play_bird", pi=pi, card=value,
                                       habitat=fr.dest))
                return _Done(False)
            if fr.stage == "move_chosen":
                if value:
                    p.board[habitat].pop(idx)
                    p.board[value].append(pb)
                return _Done(False)
            if fr.stage == "repeat_chosen":
                if value is not None:
                    fr.stage = "done_false"
                    return _Call(Frame(
                        "execute_power", pi=pi, habitat=habitat, idx=value,
                        bird_id=p.board[habitat][value].bird_id))
                return _Done(False)
            if fr.stage == "trade_chosen":
                give, get = value
                if give:
                    p.food[give] -= 1
                    p.food[get] += 1
                return _Done(False)
            if fr.stage == "egg_eater_discarded":
                if not value:  # no egg discarded: no food gained
                    return _Done(False)
                fr.stage = "egg_eater_gain_next"
                continue
            if fr.stage == "egg_eater_gain_next":
                if fr.left <= 0:
                    return _Done(False)
                fr.left -= 1
                r = self._decide(pi, "gain_supply_choice",
                                 [Option(f"gain {x} from supply", x)
                                  for x in FOODS])
                fr.stage = "egg_eater_gain_chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "egg_eater_gain_chosen":
                p.food[value] += 1
                fr.stage = "egg_eater_gain_next"
                continue
            if fr.stage == "discard_egg_draw_discarded":
                if not value:
                    return _Done(False)
                fr.stage = "discard_egg_draw_next"
                continue
            if fr.stage == "discard_egg_draw_next":
                if fr.left <= 0:
                    return _Done(False)
                fr.left -= 1
                return _Call(Frame("draw_card_choice", pi=pi))
            if fr.stage == "tuck_chosen":
                if value is None:
                    return _Done(False)
                p.hand.remove(value)
                pb.tucked += 1
                if "draw 1 [card]" in t:
                    fr.stage = "done_false"
                    return _Call(Frame("draw_card_choice", pi=pi))
                if "lay 1 [egg] on this bird" in t:
                    if pb.eggs < pb.bird.egg_limit:
                        r = self._decide(pi, "lay_egg", [
                            Option("lay egg on this bird", True),
                            Option("skip egg", False)])
                        fr.stage = "tuck_lay_chosen"
                        if isinstance(r, _Need):
                            return r
                        value = r.value
                        continue
                    return _Done(False)
                if "gain 1 [invertebrate] or [seed] from the supply" in t:
                    r = self._decide(pi, "gain_supply_choice", [
                        Option("gain invertebrate", "invertebrate"),
                        Option("gain seed", "seed")])
                    fr.stage = "tuck_gain_chosen"
                    if isinstance(r, _Need):
                        return r
                    value = r.value
                    continue
                m2 = re.search(r"gain 1 \[(seed|fruit|invertebrate)\] "
                               r"from the supply", t)
                if m2:
                    p.food[m2.group(1)] += 1
                return _Done(False)
            if fr.stage == "tuck_lay_chosen":
                if value:
                    pb.eggs += 1
                return _Done(False)
            if fr.stage == "tuck_gain_chosen":
                p.food[value] += 1
                return _Done(False)
            if fr.stage == "all_lay_next":
                if fr.k < self.num_players:
                    q = (pi + fr.k) % self.num_players
                    fr.k += 1
                    return _Call(Frame("lay_egg_on_nest", pi=q, nest=fr.nest,
                                       exclude=None, optional=False))
                fr.stage = "done_false"
                return _Call(Frame("lay_egg_on_nest", pi=pi, nest=fr.nest,
                                   exclude=None, optional=True))
            if fr.stage == "draw_next":
                if fr.left <= 0:
                    if fr.discard_flag:
                        self._discard_at_end += 1
                    return _Done(False)
                fr.left -= 1
                return _Call(Frame("draw_card_choice", pi=pi))
            if fr.stage == "fewest_next":
                while fr.k < self.num_players:
                    q = (pi + fr.k) % self.num_players
                    fr.k += 1
                    if fr.counts[q] == fr.fewest:
                        if fr.mode == "draw":
                            return _Call(Frame("draw_card_choice", pi=q))
                        return _Call(Frame("gain_die", pi=q))
                return _Done(False)
            if fr.stage == "each_die_start_chosen":
                fr.start_player = value
                fr.k = 0
                fr.stage = "each_die_next"
                continue
            if fr.stage == "each_die_next":
                if fr.k >= self.num_players:
                    return _Done(False)
                q = (fr.start_player + fr.k) % self.num_players
                fr.k += 1
                return _Call(Frame("gain_die", pi=q))
            if fr.stage == "draft_next":
                if fr.k >= self.num_players:
                    p.hand.append(fr.pool[0])
                    return _Done(False)
                q = (pi + fr.k) % self.num_players
                fr.k += 1
                r = self._decide(q, "draft_card",
                                 [Option(f"take {BIRDS[c].name}", c)
                                  for c in fr.pool])
                fr.stage = "draft_chosen"
                fr.draft_player = q
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "draft_chosen":
                fr.pool.remove(value)
                self.players[fr.draft_player].hand.append(value)
                fr.stage = "draft_next"
                continue
            if fr.stage == "done_false":
                return _Done(False)
            raise ValueError(fr.stage)

    def _f_lay_egg_on_nest(self, fr, value):
        p = self.players[fr.pi]
        while True:
            if fr.stage == "start":
                targets = [(h, i) for h, i, pb in p.placed()
                           if pb.bird.nest in (fr.nest, "wild")
                           and pb.eggs < pb.bird.egg_limit
                           and (h, i) != fr.exclude]
                if not targets:
                    return _Done(False)
                options = [Option(f"lay egg on {p.board[h][i].bird.name} ({h})",
                                  (h, i)) for h, i in targets]
                if fr.optional:
                    options.append(Option("lay no egg", None))
                r = self._decide(fr.pi, "lay_egg", options)
                fr.stage = "chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "chosen":
                if value is None:
                    return _Done(False)
                h, i = value
                p.board[h][i].eggs += 1
                return _Done(True)
            raise ValueError(fr.stage)

    # ---------- pink powers ----------
    def _f_resolve_pink(self, fr, value):
        while True:
            if fr.stage == "start":
                events, self._events = self._events, []
                if self.num_players == 1 or not events:
                    return _Done()
                # Snapshot the queue up front: pink effects never move or
                # play birds, so board coordinates and pink_used membership
                # cannot change under us during resolution. Owners resolve
                # clockwise from the next player (documented convention).
                fr.queue = []
                for k in range(1, self.num_players):
                    q = (fr.active + k) % self.num_players
                    qp = self.players[q]
                    for h, i, pb in list(qp.placed()):
                        if pb.bird.power_color != "pink" \
                                or (h, i) in qp.pink_used:
                            continue
                        if self._pink_triggered(pb.bird.power_text or "",
                                                fr.active, events):
                            fr.queue.append((q, h, i, pb.bird_id))
                fr.pos = 0
                fr.stage = "next"
                continue
            if fr.stage == "next":
                if fr.pos >= len(fr.queue):
                    return _Done()
                fr.current = fr.queue[fr.pos]
                fr.pos += 1
                q, h, i, bird_id = fr.current
                fr.stage = "after_maybe"
                return _Call(Frame("maybe_pink", pi=q, habitat=h, idx=i,
                                   bird_id=bird_id))
            if fr.stage == "after_maybe":
                if value:  # declining preserves the power for a later trigger
                    q, h, i, _ = fr.current
                    self.players[q].pink_used.add((h, i))
                fr.stage = "next"
                continue
            raise ValueError(fr.stage)

    def _pink_triggered(self, text, active, events):
        for ev in events:
            if ev[1] != active:
                continue
            if ev[0] == "lay_eggs" and "lay eggs" in text:
                return True
            if ev[0] == "play_bird" and f"plays a bird in their [{ev[2]}]" in text:
                return True
            if ev[0] == "predator_success" and "[predator] succeeds" in text:
                return True
            if ev[0] == "gain_rodent" and "gain any number of [rodent]" in text:
                return True
        return False

    def _f_maybe_pink(self, fr, value):
        pi, habitat, idx = fr.pi, fr.habitat, fr.idx
        while True:
            pb = self.players[pi].board[habitat][idx]
            if fr.stage == "start":
                assert getattr(fr, "bird_id", None) in (None, pb.bird_id), \
                    "pink frame coordinates no longer point at its bird"
                r = self._decide(pi, "power", [
                    Option(f"use {pb.bird.name} pink power", True),
                    Option(f"skip {pb.bird.name} pink power", False)])
                fr.stage = "chosen"
                if isinstance(r, _Need):
                    return r
                value = r.value
                continue
            if fr.stage == "chosen":
                if not value:
                    return _Done(False)
                t = pb.bird.power_text or ""
                m = re.search(r"lay 1 \[egg\] on (another bird|a bird) "
                              r"with a \[(bowl|ground|cavity)\] nest", t)
                if m:
                    fr.stage = "done_true"
                    return _Call(Frame(
                        "lay_egg_on_nest", pi=pi, nest=m.group(2),
                        exclude=(habitat, idx)
                        if m.group(1) == "another bird" else None,
                        optional=False))
                if "gain 1 [die] from the birdfeeder" in t:
                    fr.stage = "done_true"
                    return _Call(Frame("gain_die", pi=pi))
                if "gain 1 [fish] from the supply" in t:
                    self.players[pi].food["fish"] += 1
                    return _Done(True)
                if "gain 1 [invertebrate] from the supply" in t:
                    self.players[pi].food["invertebrate"] += 1
                    return _Done(True)
                if "tuck 1 [card] from your hand" in t:
                    p = self.players[pi]
                    if p.hand:
                        r = self._decide(pi, "tuck_card",
                                         [Option(f"tuck {BIRDS[c].name}", c)
                                          for c in p.hand]
                                         + [Option("tuck nothing", None)])
                        fr.stage = "tuck_chosen"
                        if isinstance(r, _Need):
                            return r
                        value = r.value
                        continue
                    return _Done(True)
                if "cache 1 [rodent]" in t:
                    pb.cached += 1
                    return _Done(True)
                raise NotImplementedError(
                    f"unimplemented pink power: {pb.bird.name}: {t}")
            if fr.stage == "tuck_chosen":
                if value is not None:
                    self.players[pi].hand.remove(value)
                    pb.tucked += 1
                return _Done(True)
            if fr.stage == "done_true":
                return _Done(True)
            raise ValueError(fr.stage)

    # ---------- scoring ----------
    def goal_count(self, pi, goal):
        p = self.players[pi]
        if goal.startswith("birds_"):
            return len(p.board[goal[6:]])
        if goal.startswith("eggs_") and goal[5:] in HABITATS:
            return sum(pb.eggs for pb in p.board[goal[5:]])
        if goal.endswith("_birds_egg"):
            nest = goal[:-10]
            return sum(1 for _, _, pb in p.placed()
                       if pb.bird.nest in (nest, "wild") and pb.eggs >= 1)
        if goal.startswith("eggs_"):
            nest = goal[5:]
            return sum(pb.eggs for _, _, pb in p.placed()
                       if pb.bird.nest in (nest, "wild"))
        if goal == "egg_sets":
            return min(sum(pb.eggs for pb in p.board[h]) for h in HABITATS)
        if goal == "total_birds":
            return sum(len(p.board[h]) for h in HABITATS)
        raise ValueError(goal)

    def _score_round_goal(self, rnd):
        goal = self.goals[rnd - 1]
        counts = [self.goal_count(pi, goal) for pi in range(self.num_players)]
        if self.goal_side == "blue":
            points = [min(c, 5) for c in counts]
        else:
            points = [0] * self.num_players
            places = GREEN_POINTS[rnd]
            ranked = sorted(set(c for c in counts if c >= 1), reverse=True)
            place = 0
            for value in ranked:
                tied = [pi for pi, c in enumerate(counts) if c == value]
                total = sum(places[place + j] if place + j < 3 else 0
                            for j in range(len(tied)))
                for pi in tied:
                    points[pi] = total // len(tied)
                place += len(tied)
        for pi, pts in enumerate(points):
            self.players[pi].goal_points += pts
        self.log.append(f"round {rnd} goal {goal}: counts={counts} points={points}")

    def bonus_score(self, pi, bonus_id):
        p = self.players[pi]
        card = BONUS_CARDS[bonus_id]
        name = card.name
        birds = [pb for _, _, pb in p.placed()]
        if name == "Ecologist":
            return 2 * min(len(p.board[h]) for h in HABITATS)
        if name == "Oologist":
            n = sum(1 for pb in birds if pb.eggs >= 1)
            return 6 if n >= 9 else 3 if n >= 7 else 0
        if name == "Breeding Manager":
            return sum(1 for pb in birds if pb.eggs >= 4)
        if name == "Visionary Leader":
            n = len(p.hand)
            return 7 if n >= 8 else 4 if n >= 5 else 0
        if name == "Backyard Birder":  # dataset VP string corrected: 7+ for 6
            n = sum(1 for pb in birds if "Backyard Birder" in pb.bird.bonus_flags)
            return 6 if n >= 7 else 3 if n >= 5 else 0
        flag = name  # per-bird qualifying flags from dataset
        n = sum(1 for pb in birds if flag in pb.bird.bonus_flags)
        m = re.match(r"(\d)\[point\] per bird", card.vp)
        if m:
            return int(m.group(1)) * n
        # thresholds like "2 to 3 birds: 3[point]; 4+ birds: 7[point]"
        best = 0
        for lo, hi, pts in re.findall(
                r"(\d+)(?: to (\d+)|\+)? birds: (\d+)\[point\]", card.vp):
            lo_i, pts_i = int(lo), int(pts)
            if n >= lo_i and (not hi or n <= int(hi)):
                best = max(best, pts_i)
            elif hi and n > int(hi):
                pass  # higher tier handled by its own clause
        # exact-count top tiers e.g. Forester "5 birds: 8" also applies above 5
        for exact, pts in re.findall(r"; (\d+) birds: (\d+)\[point\]", card.vp):
            if n >= int(exact):
                best = max(best, int(pts))
        return best

    def _final_score(self, pi):
        p = self.players[pi]
        birds = sum(pb.bird.points for _, _, pb in p.placed())
        bonus = sum(self.bonus_score(pi, c) for c in p.bonus)
        eggs = sum(pb.eggs for _, _, pb in p.placed())
        cached = sum(pb.cached for _, _, pb in p.placed())
        tucked = sum(pb.tucked for _, _, pb in p.placed())
        total = birds + bonus + p.goal_points + eggs + cached + tucked
        return {"birds": birds, "bonus": bonus, "goals": p.goal_points,
                "eggs": eggs, "cached": cached, "tucked": tucked,
                "total": total, "leftover_food": sum(p.food.values())}

    def winners(self):
        assert self.scores
        best = max((s["total"], s["leftover_food"]) for s in self.scores)
        return [i for i, s in enumerate(self.scores)
                if (s["total"], s["leftover_food"]) == best]


# (bird_id, capped food counts) -> sorted payment plans; see
# Game._food_payment_plans. Process-global and append-only; plans are
# immutable tuples, safe to share across games and clones.
_FOOD_PLAN_CACHE: dict = {}

_FRAME_HANDLERS = {
    "run": Game._f_run,
    "setup_player": Game._f_setup_player,
    "take_turn": Game._f_take_turn,
    "habitat_action": Game._f_habitat_action,
    "activate_row": Game._f_activate_row,
    "gain_die": Game._f_gain_die,
    "gain_specific": Game._f_gain_specific,
    "lay_eggs": Game._f_lay_eggs,
    "draw_card_choice": Game._f_draw_card_choice,
    "discard_egg": Game._f_discard_egg,
    "play_bird": Game._f_play_bird,
    "maybe_power": Game._f_maybe_power,
    "execute_power": Game._f_execute_power,
    "lay_egg_on_nest": Game._f_lay_egg_on_nest,
    "resolve_pink": Game._f_resolve_pink,
    "maybe_pink": Game._f_maybe_pink,
}
