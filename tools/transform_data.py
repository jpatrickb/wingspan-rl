#!/usr/bin/env python3
"""Normalize Wingsearch JSON (fetched separately) into compact base-game data.

Usage: transform_data.py <birds.json> <bonus.json> <goals.json> <out.json>
Inputs are the Wingsearch dataset files (GPL-3.0; upstream version/commit
was not recorded -- see NOTICE). Strips flavor text/art/rulings; keeps
factual attributes plus the dataset's short mechanical power text and
bonus condition/VP strings, which the engine dispatches on.
"""
import json, sys

master, bonus, goals, out = sys.argv[1:5]
birds = json.load(open(master))
bonus_cards = json.load(open(bonus))
goal_rows = json.load(open(goals))

FOODS = ["invertebrate", "seed", "fish", "fruit", "rodent"]
BONUS_FLAGS = ["Anatomist","Backyard Birder","Bird Counter","Bird Feeder","Breeding Manager",
 "Cartographer","Ecologist","Enclosure Builder","Falconer","Fishery Manager","Food Web Expert",
 "Forester","Historian","Large Bird Specialist","Nest Box Builder","Omnivore Specialist",
 "Oologist","Passerine Specialist","Photographer","Platform Builder","Prairie Manager",
 "Rodentologist","Viticulturalist","Visionary Leader","Wetland Scientist","Wildlife Gardener"]

def x(v): return v == "X"
def num(v): return int(v) if isinstance(v, (int, float)) else 0

out_birds = []
for b in birds:
    if b.get("Set") != "core" or x(b.get("Swift Start")):
        continue
    slash = b.get("/ (food cost)") == "/"
    cost = {}
    for f in FOODS:
        c = num(b.get(f.capitalize()))
        if c: cost[f] = c
    if slash:
        # each alternative listed as 1; total is 1 -> represent as choice group
        cost = {"slash": sorted(cost.keys())}
    wild = num(b.get("Wild (food)"))
    if wild: cost["wild"] = wild
    out_birds.append({
        "name": b["Common name"].strip(),
        "scientific": b.get("Scientific name"),
        "habitats": [h for h in ("forest","grassland","wetland") if x(b.get(h.capitalize()))],
        "food_cost": cost,
        "points": num(b.get("Victory points")),
        "nest": (b.get("Nest type") or "none").lower(),
        "egg_limit": num(b.get("Egg limit")),
        "wingspan": num(b.get("Wingspan")),
        "power_color": (b.get("Color") or "none").lower(),
        "power_text": b.get("Power text"),
        "predator": x(b.get("Predator")), "flocking": x(b.get("Flocking")),
        "bonus_icon": x(b.get("Bonus card")),
        "bonus_flags": [f for f in BONUS_FLAGS if x(b.get(f))],
    })
out_birds.sort(key=lambda b: b["name"])

out_bonus = []
for c in bonus_cards:
    if c.get("Set") != "core" or "Fan Made" in c["Bonus card"]:
        continue
    out_bonus.append({"name": c["Bonus card"].strip(), "condition": c.get("Condition"),
                      "vp": c.get("VP"), "percent": c.get("%")})
out_bonus.sort(key=lambda c: c["name"])

out_goals = [{"goal": g["Goal"], "reverse": g.get("Reverse")}
             for g in goal_rows if g.get("Set") == "core"]

json.dump({"birds": out_birds, "bonus_cards": out_bonus, "goals": out_goals},
          open(out, "w"), indent=1)
print(f"birds={len(out_birds)} bonus={len(out_bonus)} goals={len(out_goals)}")
from collections import Counter
print(Counter(b["power_color"] for b in out_birds))
