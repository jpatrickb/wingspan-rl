"""Random/greedy rollout example: python examples/rollout.py [players] [seed]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wingspan_rl import GreedyAgent, RandomAgent, WingspanEnv


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    env = WingspanEnv(n)
    obs, info = env.reset(seed=seed)
    agents = [GreedyAgent(seed)] + [RandomAgent(seed + i) for i in range(1, n)]
    steps = 0
    while True:
        action = agents[info["player"]].act(env, obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        if terminated:
            break
    print(f"{n} players, seed {seed}, {steps} decisions")
    for i, s in enumerate(info["scores"]):
        print(f"  player {i} ({'greedy' if i == 0 else 'random'}): {s}")
    print("winners:", info["winners"], "rewards:", info["rewards"])


if __name__ == "__main__":
    main()
