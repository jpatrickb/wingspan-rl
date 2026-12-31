"""Cloneability tests: independence, mid-power/mid-pink clones,
determinism after clone, env cloning, and the MCTS demo."""
import importlib.util
import random
from pathlib import Path

from wingspan_rl import Game, WingspanEnv


def snapshot(g):
    """Plain-data fingerprint of everything a clone must preserve."""
    return (
        g.round, g.done, list(g.deck), list(g.discard), list(g.tray),
        list(g.feeder), list(g.goals), g.rng.getstate(),
        [(list(p.hand), list(p.bonus), dict(p.food), p.goal_points,
          set(p.pink_used),
          {h: [(pb.bird_id, pb.eggs, pb.cached, pb.tucked)
               for pb in p.board[h]] for h in p.board})
         for p in g.players],
        None if g.decision is None else (
            g.decision.player, g.decision.kind,
            [o.label for o in g.decision.options]),
        [(fr.kind, fr.stage) for fr in g._stack],
    )


def play_steps(g, steps, seed=1):
    rng = random.Random(seed)
    for _ in range(steps):
        if g.done:
            break
        g.choose(rng.randrange(len(g.decision.options)))
    return g


def finish(g, seed=7):
    """Finish with a fixed policy; return (decision trace, scores)."""
    rng = random.Random(seed)
    trace = []
    while not g.done:
        d = g.decision
        trace.append((d.player, d.kind, tuple(o.label for o in d.options)))
        idx = 0 if d.kind == "power" else rng.randrange(len(d.options))
        g.choose(idx)
    return trace, [dict(s) for s in g.scores], g.winners()


def mid_game(n=2, seed=42, steps=80):
    g = Game(n, seed=seed)
    g.start()
    return play_steps(g, steps)


def test_clone_independence():
    g = mid_game()
    before = snapshot(g)
    clone = g.clone()
    assert snapshot(clone) == before
    # Step and mutate the clone hard; the original must not move.
    play_steps(clone, 60, seed=3)
    clone.players[0].hand.clear()
    clone.players[0].food["seed"] += 99
    for h in clone.players[0].board:
        for pb in clone.players[0].board[h]:
            pb.eggs = 0
    clone.deck.clear()
    clone.feeder.clear()
    assert snapshot(g) == before
    # And vice versa: stepping the original leaves a fresh clone alone.
    clone2 = g.clone()
    play_steps(g, 30, seed=4)
    assert snapshot(clone2) == before


def test_clone_determinism_at_many_points():
    # Clone at arbitrary decision points; identical choices from original
    # and clone must give identical traces and scores (RNG state included).
    for steps in range(0, 161, 16):
        g = Game(3, seed=17)
        g.start()
        play_steps(g, steps, seed=2)
        if g.done:
            continue
        clone = g.clone()
        assert finish(g) == finish(clone)


def _find_state_with_frame(kinds, players=3):
    """Search random games for a decision whose continuation stack holds
    one of `kinds`; return that game (deterministic search)."""
    for seed in range(200):
        g = Game(players, seed=seed)
        g.start()
        rng = random.Random(seed)
        while not g.done:
            if any(fr.kind in kinds for fr in g._stack):
                return g
            idx = 0 if g.decision.kind == "power" else rng.randrange(
                len(g.decision.options))
            g.choose(idx)
    raise AssertionError(f"no state with frame {kinds} found")


def test_clone_mid_power_resolution():
    g = _find_state_with_frame({"execute_power", "maybe_power"})
    assert any(fr.kind in ("execute_power", "maybe_power") for fr in g._stack)
    clone = g.clone()
    assert snapshot(clone) == snapshot(g)
    assert finish(g) == finish(clone)


def test_clone_mid_pink_response():
    g = _find_state_with_frame({"resolve_pink", "maybe_pink"})
    assert any(fr.kind in ("resolve_pink", "maybe_pink") for fr in g._stack)
    clone = g.clone()
    assert snapshot(clone) == snapshot(g)
    # Decline/use choices from here must play out identically.
    assert finish(g) == finish(clone)


def test_clone_before_start_and_after_done():
    g = Game(2, seed=5)
    clone = g.clone()
    g.start()
    clone.start()
    assert finish(g) == finish(clone)
    done_clone = g.clone()
    assert done_clone.done and done_clone.scores == g.scores
    assert snapshot(done_clone) == snapshot(g)


def test_env_clone():
    env = WingspanEnv(2)
    obs, info = env.reset(seed=4)
    rng = random.Random(0)
    for _ in range(40):
        obs, _, terminated, _, info = env.step(
            rng.randrange(len(info["options"])))
        assert not terminated
    clone = env.clone()
    assert clone._info()["options"] == info["options"]
    # Stepping the clone must not disturb the original env.
    clone_obs, _, _, _, clone_info = clone.step(0)
    assert env._info()["options"] == info["options"]
    # Same actions from both -> same observations and outcome.
    env.step(0)
    rng = random.Random(9)
    while True:
        action = rng.randrange(len(env.game.decision.options))
        o1, r1, t1, _, i1 = env.step(action)
        o2, r2, t2, _, i2 = clone.step(action)
        assert (o1 == o2).all() and r1 == r2 and t1 == t2
        assert i1["options"] == i2["options"]
        if t1:
            assert i1["scores"] == i2["scores"]
            break


def test_mcts_demo_search():
    path = Path(__file__).resolve().parents[1] / "examples" / "mcts_demo.py"
    spec = importlib.util.spec_from_file_location("mcts_demo", path)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    g = mid_game(2, seed=42, steps=90)
    before = snapshot(g)
    best, stats = demo.uct_search(g, iterations=60, seed=1)
    assert 0 <= best < len(g.decision.options)
    assert sum(v for v, _ in stats.values()) == 60
    assert snapshot(g) == before  # search never mutates the root game


def test_clone_at_every_decision_point():
    g = Game(3, seed=8)
    g.start()
    rng = random.Random(8)
    clones = 0
    while not g.done:
        before = snapshot(g)
        clone = g.clone()
        clones += 1
        assert snapshot(clone) == before
        clone.choose(rng.randrange(len(clone.decision.options)))
        assert snapshot(g) == before
        g.choose(rng.randrange(len(g.decision.options)))
    assert clones > 200


def test_pickle_round_trip_mid_game():
    # Plain-data frames must survive pickling: catches hidden object
    # references (generators, match objects, PlacedBird) in frame locals.
    import pickle
    g = _find_state_with_frame({"execute_power", "maybe_power", "resolve_pink"})
    restored = pickle.loads(pickle.dumps(g))
    assert snapshot(restored) == snapshot(g)
    assert finish(g) == finish(restored)


def test_illegal_choose_leaves_state_untouched():
    import pytest
    g = mid_game()
    before = snapshot(g)
    with pytest.raises(AssertionError):
        g.choose(len(g.decision.options) + 1)
    with pytest.raises(AssertionError):
        g.choose(-1)
    assert snapshot(g) == before
