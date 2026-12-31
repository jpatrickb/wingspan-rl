import random
from collections import Counter

import pytest

from wingspan_rl import BIRDS, BONUS_CARDS, Game, GreedyAgent, RandomAgent, WingspanEnv
from wingspan_rl.cards import BIRD_BY_NAME, FOODS
from wingspan_rl.engine import Frame, PlacedBird


def drive_random(game, seed=0, bias_play=False):
    rng = random.Random(seed)
    steps = 0
    while not game.done:
        d = game.decision
        idx = rng.randrange(len(d.options))
        if bias_play and d.kind == "power":
            idx = 0
        game.choose(idx)
        steps += 1
        assert steps < 20000
    return steps


def fresh_game(n=2, seed=3):
    g = Game(n, seed=seed)
    g.start()
    return g


def skip_setup(g):
    while g.decision and g.decision.kind.startswith("setup"):
        # keep first bonus; keep 0 birds / all food for determinism of resources
        if g.decision.kind == "setup_bonus":
            g.choose(0)
        else:
            idx = next(i for i, o in enumerate(g.decision.options) if len(o.data[0]) == 0)
            g.choose(idx)


# ---------- data ----------
def test_card_counts():
    assert len(BIRDS) == 170
    assert len(BONUS_CARDS) == 26
    colors = Counter(b.power_color for b in BIRDS)
    assert colors == {"brown": 116, "white": 36, "pink": 12, "none": 6}


def test_spot_check_cards():
    coot = BIRD_BY_NAME["American Coot"]
    assert (coot.points, coot.nest, coot.egg_limit, coot.wingspan) == (3, "platform", 5, 61)
    assert coot.food_cost == {"seed": 1, "wild": 1}
    assert BIRD_BY_NAME["American Robin"].food_cost == {"slash": ["fruit", "invertebrate"]}
    assert BIRD_BY_NAME["Common Raven"].food_cost == {"rodent": 1, "wild": 2}


# ---------- setup ----------
def test_setup_deal():
    g = fresh_game(3)
    assert len(g.tray) == 3 and len(g.feeder) == 5 and len(g.goals) == 4
    for p in g.players:
        assert len(p.hand) == 5 and len(p.bonus) == 2
        assert sum(p.food.values()) == 5


def test_setup_keep_costs_food():
    g = fresh_game(1)
    g.choose(0)  # bonus
    idx = next(i for i, o in enumerate(g.decision.options) if len(o.data[0]) == 3)
    g.choose(idx)
    assert len(g.players[0].hand) == 3
    assert sum(g.players[0].food.values()) == 2  # 5 - 3 kept


# ---------- costs ----------
def test_food_payment_wild_and_two_for_one():
    g = fresh_game(1)
    skip_setup(g)
    p = g.players[0]
    bird = BIRD_BY_NAME["American Coot"]  # seed + wild
    p.food = Counter({"seed": 1, "fruit": 1})
    plans = g._food_payment_plans(0, bird)
    assert (0, 1, 0, 1, 0) in plans  # seed + fruit-as-wild (FOODS order)
    p.food = Counter({"fruit": 3})  # no seed: 2-for-1 for seed, 1 fruit as wild
    assert g._food_payment_plans(0, bird)
    p.food = Counter({"fruit": 2})
    assert not g._food_payment_plans(0, bird)


def test_egg_cost_by_column():
    g = fresh_game(1)
    skip_setup(g)
    p = g.players[0]
    cheap = next(b for b in BIRDS if b.total_food_cost == 0 and "forest" in b.habitats)
    p.hand = [cheap.id]
    p.food = Counter()
    assert g._can_afford(0, cheap, "forest")  # column 1: 0 eggs
    p.board["forest"] = [PlacedBird(cheap.id) for _ in range(3)]
    assert not g._can_afford(0, cheap, "forest")  # column 4: 2 eggs, none held
    p.board["forest"][0].eggs = 2
    assert g._can_afford(0, cheap, "forest")


# ---------- actions ----------
def test_gain_food_and_reroll_rule():
    g = fresh_game(1)
    skip_setup(g)
    g.feeder = ["seed"] * 5
    # all same face -> reroll must be offered during gain-food
    decision = g._drive(Frame("gain_die", pi=0))
    assert any(o.data[0] == "reroll" for o in decision.options)


def test_lay_eggs_respects_limit():
    g = fresh_game(1)
    skip_setup(g)
    p = g.players[0]
    bird = BIRD_BY_NAME["American Coot"]  # egg limit 5
    pb = PlacedBird(bird.id, eggs=5)
    p.board["wetland"] = [pb]
    decision = g._drive(Frame("lay_eggs", pi=0, amount=2))
    assert decision is None  # nowhere to lay: eggs lost, no decision
    assert pb.eggs == 5


def test_brown_powers_right_to_left():
    g = fresh_game(1)
    skip_setup(g)
    p = g.players[0]
    # two brown cache-seed birds; record activation order via decision labels
    cache_birds = [b for b in BIRDS if b.power_text and b.power_text.startswith("Cache 1 [seed]")]
    assert len(cache_birds) >= 2
    p.board["forest"] = [PlacedBird(cache_birds[0].id), PlacedBird(cache_birds[1].id)]
    labels = []
    decision = g._drive(Frame("activate_row", pi=0, habitat="forest"))
    while decision is not None:
        labels.append(decision.options[0].label)
        decision = g.choose(0)  # use power
    assert cache_birds[1].name in labels[0]  # rightmost first
    assert cache_birds[0].name in labels[1]
    assert all(pb.cached == 1 for pb in p.board["forest"])


def test_predator_hunt_threshold():
    g = fresh_game(1)
    skip_setup(g)
    p = g.players[0]
    owl = next(b for b in BIRDS if b.power_text and "less than 75cm" in b.power_text)
    habitat = owl.habitats[0]
    p.board[habitat] = [PlacedBird(owl.id)]
    small = next(b for b in BIRDS if b.wingspan < 75)
    g.deck = [small.id]
    assert g._drive(Frame("execute_power", pi=0, habitat=habitat, idx=0)) is None
    assert p.board[habitat][0].tucked == 1
    big = next(b for b in BIRDS if b.wingspan >= 75)
    g.deck = [big.id]
    assert g._drive(Frame("execute_power", pi=0, habitat=habitat, idx=0)) is None
    assert p.board[habitat][0].tucked == 1 and big.id in g.discard


# ---------- scoring ----------
def test_goal_scoring_green_ties_and_blue():
    g = fresh_game(3)
    skip_setup(g)
    g.goals = ["birds_forest"] * 4
    for i, n in enumerate([2, 2, 1]):
        g.players[i].board["forest"] = [PlacedBird(BIRDS[0].id) for _ in range(n)]
    g._score_round_goal(1)  # 4/1/0; tie for 1st: (4+1)//2 = 2 each; 3rd gets 0
    assert [p.goal_points for p in g.players] == [2, 2, 0]
    g2 = Game(2, seed=1, goal_side="blue")
    g2.start(); skip_setup(g2)
    g2.goals = ["total_birds"] * 4
    g2.players[0].board["forest"] = [PlacedBird(BIRDS[0].id) for _ in range(5)]
    g2.players[0].board["grassland"] = [PlacedBird(BIRDS[1].id) for _ in range(3)]
    g2._score_round_goal(1)
    assert g2.players[0].goal_points == 5  # capped at 5
    assert g2.players[1].goal_points == 0


def test_bonus_scoring():
    g = fresh_game(1)
    skip_setup(g)
    p = g.players[0]
    predators = [b for b in BIRDS if b.predator][:3]
    p.board["forest"] = [PlacedBird(b.id) for b in predators]
    falconer = next(c.id for c in BONUS_CARDS if c.name == "Falconer")
    assert g.bonus_score(0, falconer) == 6  # 2 per predator
    ecologist = next(c.id for c in BONUS_CARDS if c.name == "Ecologist")
    assert g.bonus_score(0, ecologist) == 0  # fewest habitat has 0


def test_final_score_components():
    g = fresh_game(1)
    skip_setup(g)
    p = g.players[0]
    pb = PlacedBird(BIRD_BY_NAME["American Coot"].id, eggs=2, cached=1, tucked=3)
    p.board["wetland"] = [pb]
    s = g._final_score(0)
    assert s["birds"] == 3 and s["eggs"] == 2 and s["cached"] == 1 and s["tucked"] == 3
    assert s["total"] == 3 + s["bonus"] + s["goals"] + 6


# ---------- full games / env ----------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_full_random_game(n):
    g = fresh_game(n, seed=11)
    drive_random(g, seed=n, bias_play=True)
    assert g.done and len(g.scores) == n
    assert all(s["total"] >= 0 for s in g.scores)
    assert g.winners()


def test_determinism():
    results = []
    for _ in range(2):
        g = fresh_game(2, seed=99)
        drive_random(g, seed=5)
        results.append([s["total"] for s in g.scores])
    assert results[0] == results[1]


def test_env_api_and_mask():
    env = WingspanEnv(2)
    obs, info = env.reset(seed=4)
    assert obs.shape == (env.observation_space_shape[0],)
    mask = info["action_mask"]
    assert mask[:len(info["options"])].all() and not mask[len(info["options"]):].any()
    with pytest.raises(AssertionError):
        env.step(len(info["options"]) + 5)
    agent = RandomAgent(0)
    while True:
        obs, reward, terminated, truncated, info = env.step(agent.act(env, obs, info))
        if terminated:
            break
    assert set(info["rewards"]) == {0, 1}
    assert info["winners"]


def test_greedy_beats_random_on_average():
    greedy_total = random_total = 0
    for seed in range(10):
        env = WingspanEnv(2)
        obs, info = env.reset(seed=seed)
        agents = [GreedyAgent(seed), RandomAgent(seed)]
        while True:
            obs, r, term, trunc, info = env.step(agents[info["player"]].act(env, obs, info))
            if term:
                break
        greedy_total += info["scores"][0]["total"]
        random_total += info["scores"][1]["total"]
    assert greedy_total > random_total


def test_card_conservation_invariant():
    g = fresh_game(3, seed=17)
    rng = random.Random(2)
    while not g.done:
        g.choose(rng.randrange(len(g.decision.options)))
        seen = list(g.deck) + list(g.discard) + list(g.tray)
        for p in g.players:
            seen += p.hand
            seen += [pb.bird_id for _, _, pb in p.placed()]
        tucked = sum(pb.tucked for p in g.players for _, _, pb in p.placed())
        assert len(seen) + tucked == 170
        assert len(set(seen)) == len(seen)
        assert 1 <= len(g.feeder) <= 5
