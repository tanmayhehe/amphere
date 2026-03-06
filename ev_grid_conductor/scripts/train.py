"""
Train the Q-Learning agent.

Usage:
    python scripts/train.py                        # 500 episodes
    python scripts/train.py --episodes 1000        # more training
    python scripts/train.py --resume models/agent.json
"""

import sys, os, argparse, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from environment.grid_env import EVGridEnv
from agent.q_learning import QLearningAgent

MODEL_PATH   = os.path.join(os.path.dirname(__file__), "..", "models", "agent.json")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "metrics.json")


def moving_avg(values, n=20):
    subset = values[-n:] if values else [0]
    return sum(subset) / len(subset)


def train(episodes=500, resume=None):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    env = EVGridEnv(seed=42)

    if resume and os.path.exists(resume):
        agent = QLearningAgent.load(resume)
    else:
        agent = QLearningAgent(n_stations=env.action_size)
        print(f"New agent — state size: {env.state_size}, actions: {env.action_size}")

    metrics = []
    t0 = time.time()
    print(f"\nTraining for {episodes} episodes...\n")

    for ep in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        no_wait = 0
        overloads = 0

        for _ in range(200):
            action, key = agent.choose_action(state)
            next_state, reward, done, info, _ = env.step(action)
            agent.learn(key, action, reward, next_state)

            total_reward += reward
            no_wait      += int(info["wait_min"] == 0)
            overloads    += int(info["grid_overload"])
            state = next_state
            if done:
                break

        agent.end_episode(total_reward)
        ma = moving_avg(agent.ep_rewards)

        metrics.append({
            "episode": ep, "reward": round(total_reward, 1),
            "moving_avg": round(ma, 1), "epsilon": round(agent.epsilon, 4),
            "q_states": len(agent.q),
            "no_wait_pct": round(100 * no_wait / 200, 1),
            "overloads": overloads,
        })

        print(f"  ep {ep:4d}/{episodes}  reward={total_reward:+8.0f}  "
              f"ma={ma:+8.0f}  ε={agent.epsilon:.3f}  "
              f"no-wait={round(100*no_wait/200)}%  states={len(agent.q):,}")

        if ep % 50 == 0:
            agent.save(MODEL_PATH)
            with open(METRICS_PATH, "w") as f:
                json.dump(metrics, f, indent=2)

    agent.save(MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nDone in {time.time()-t0:.1f}s — model saved to {MODEL_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--resume",   type=str, default=None)
    args = p.parse_args()
    train(episodes=args.episodes, resume=args.resume)
