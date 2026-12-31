"""Small UCT (MCTS) demonstration built on Game.clone().

Usage: python examples/mcts_demo.py [iterations] [seed]

Plays a greedy-vs-random game to a mid-game decision, then runs UCT search
from that state: each tree node holds a cloned game, expansion clones and
steps, and rollouts play uniformly random choices on a clone to the end.
The original game is never mutated.

Caveats (this is a demo, not a strong player): the clone is
perfect-information (deck order and hidden hands are copied as-is), so the
search is determinized on the true state rather than sampling hidden
information; rollouts are uniform random; values are final score
difference for the root player. A serious AlphaZero-style setup would add
a policy/value network, hidden-information determinization, and many more
iterations -- the cloneable engine is the part that makes that possible.
"""
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wingspan_rl import Game, GreedyAgent, RandomAgent, WingspanEnv


@dataclass
class Node:
    game: Game
    children: dict = field(default_factory=dict)  # action -> Node
    untried: list = field(default_factory=list)
    visits: int = 0
    value_sum: float = 0.0  # from the root player's perspective

    @property
    def player(self):
        return None if self.game.done else self.game.decision.player


def _rollout(game, root_player, rng):
    """Random playout on a clone; returns root player's score margin / 20."""
    g = game.clone()
    while not g.done:
        g.choose(rng.randrange(len(g.decision.options)))
    totals = [s["total"] for s in g.scores]
    others = [t for i, t in enumerate(totals) if i != root_player]
    margin = totals[root_player] - (sum(others) / len(others) if others else 0)
    return margin / 20.0


def uct_search(root_game, iterations=200, seed=0, exploration=1.4):
    """Run UCT from root_game's current decision.

    Returns (best_action, stats) where stats maps action -> (visits,
    mean_value). root_game is not mutated."""
    assert not root_game.done and root_game.decision is not None
    rng = random.Random(seed)
    root_player = root_game.decision.player
    root = Node(game=root_game.clone(),
                untried=list(range(len(root_game.decision.options))))
    for _ in range(iterations):
        node, path = root, [root]
        # Selection: descend fully-expanded nodes. The player to move
        # maximizes their own margin, i.e. root value if they are the root
        # player and its negation otherwise.
        while not node.game.done and not node.untried and node.children:
            sign = 1.0 if node.player == root_player else -1.0
            node = max(
                node.children.values(),
                key=lambda c: sign * (c.value_sum / c.visits)
                + exploration * math.sqrt(math.log(node.visits) / c.visits))
            path.append(node)
        # Expansion: one new child, via clone + step.
        if not node.game.done and node.untried:
            action = node.untried.pop(rng.randrange(len(node.untried)))
            child_game = node.game.clone()
            child_game.choose(action)
            child = Node(
                game=child_game,
                untried=([] if child_game.done else
                         list(range(len(child_game.decision.options)))))
            node.children[action] = child
            node = child
            path.append(node)
        # Rollout + backpropagation.
        value = _rollout(node.game, root_player, rng)
        for n in path:
            n.visits += 1
            n.value_sum += value
    stats = {a: (c.visits, c.value_sum / c.visits)
             for a, c in root.children.items()}
    best = max(stats, key=lambda a: stats[a][0])  # most-visited child
    return best, stats


def main():
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    # Play greedy vs random to a round-3 action decision for player 0.
    env = WingspanEnv(2)
    obs, info = env.reset(seed=seed)
    agents = [GreedyAgent(seed), RandomAgent(seed + 1)]
    while True:
        if (env.game.round >= 3 and info["player"] == 0
                and info["kind"] == "action"):
            break
        obs, _, terminated, _, info = env.step(
            agents[info["player"]].act(env, obs, info))
        assert not terminated
    game = env.game
    print(f"mid-game state: round {game.round}, player 0 to move, "
          f"{len(game.decision.options)} options")
    best, stats = uct_search(game, iterations=iterations, seed=seed)
    for action in sorted(stats):
        visits, mean = stats[action]
        marker = " <- chosen" if action == best else ""
        print(f"  [{action}] {game.decision.options[action].label}: "
              f"visits={visits} mean_value={mean:+.3f}{marker}")
    print(f"UCT chose action {best} after {iterations} iterations "
          f"(original game untouched: still round {game.round}, "
          f"{len(game.decision.options)} options)")


if __name__ == "__main__":
    main()
