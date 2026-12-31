"""Card data loading. Data adapted from the Wingsearch dataset (derived
from TawnyFrogmouth's BGG spreadsheet); see NOTICE for provenance and
licensing (cards.json is GPL-3.0-only). Short mechanical power text from
the dataset is retained because the engine dispatches on it; flavor text
and art are not included."""
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources

FOODS = ("invertebrate", "seed", "fish", "fruit", "rodent")
HABITATS = ("forest", "grassland", "wetland")
NESTS = ("platform", "bowl", "cavity", "ground", "wild", "none")


@dataclass(frozen=True)
class Bird:
    id: int
    name: str
    scientific: str | None
    habitats: tuple[str, ...]
    food_cost: dict  # {food: n, "wild": n} or {"slash": [foods], "wild": n}
    points: int
    nest: str
    egg_limit: int
    wingspan: int
    power_color: str  # brown | white | pink | none (base game)
    power_text: str | None
    predator: bool
    flocking: bool
    bonus_icon: bool
    bonus_flags: tuple[str, ...]

    @property
    def total_food_cost(self) -> int:
        c = self.food_cost
        return (1 if "slash" in c else sum(v for k, v in c.items() if k != "wild")) + c.get("wild", 0)


@dataclass(frozen=True)
class BonusCard:
    id: int
    name: str
    condition: str
    vp: str
    percent: object


def _load():
    raw = json.loads(resources.files("wingspan_rl.data").joinpath("cards.json").read_text())
    birds = []
    for i, b in enumerate(raw["birds"]):
        birds.append(Bird(
            id=i, name=b["name"], scientific=b["scientific"],
            habitats=tuple(b["habitats"]), food_cost=b["food_cost"],
            points=b["points"], nest=b["nest"], egg_limit=b["egg_limit"],
            wingspan=b["wingspan"], power_color=b["power_color"],
            power_text=b["power_text"], predator=b["predator"],
            flocking=b["flocking"], bonus_icon=b["bonus_icon"],
            bonus_flags=tuple(b["bonus_flags"])))
    bonus = [BonusCard(i, c["name"], c["condition"], c["vp"], c["percent"])
             for i, c in enumerate(raw["bonus_cards"])]
    return birds, bonus, raw["goals"]


BIRDS, BONUS_CARDS, GOAL_FACES = _load()
BIRD_BY_NAME = {b.name: b for b in BIRDS}
BONUS_BY_NAME = {c.name: c for c in BONUS_CARDS}
