"""
Run the trained agent and export results to JSON for the dashboard.

Usage:
    python scripts/simulate.py
    python scripts/simulate.py --steps 500
    python scripts/simulate.py --no-model    # random baseline for comparison
"""

import sys, os, argparse, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from environment.grid_env import EVGridEnv
from agent.q_learning import QLearningAgent

MODEL_PATH   = os.path.join(os.path.dirname(__file__), "..", "models", "agent.json")
SNAPSHOT_OUT = os.path.join(os.path.dirname(__file__), "..", "web", "static", "snapshot.json")
HISTORY_OUT  = os.path.join(os.path.dirname(__file__), "..", "web", "static", "history.json")


def simulate(steps=300, use_model=True):
    os.makedirs(os.path.dirname(SNAPSHOT_OUT), exist_ok=True)

    env = EVGridEnv(seed=int(time.time()) % 9999)

    if use_model and os.path.exists(MODEL_PATH):
        agent  = QLearningAgent.load(MODEL_PATH)
        policy = "trained"
    else:
        agent  = QLearningAgent(n_stations=env.action_size, epsilon=1.0)
        policy = "random"
        print("No model found — using random policy.")

    print(f"Running {steps} steps with {policy} policy...\n")

    state, _  = env.reset()
    history   = []
    total_r   = 0
    no_wait   = 0

    for step in range(steps):
        action, _ = agent.choose_action(state)
        ns, reward, done, info, _ = env.step(action)

        total_r += reward
        no_wait += int(info["wait_min"] == 0)
        history.append({
            "step": step, "hour": info["hour"],
            "vehicle": info["vehicle"]["id"],
            "battery_pct": info["vehicle"]["battery_pct"],
            "station_area": info["station_area"],
            "dist_km": info["dist_km"],
            "kwh_charged": info["kwh_charged"],
            "wait_min": info["wait_min"],
            "reward": info["reward"],
            "grid_overload": info["grid_overload"],
        })

        if step % 10 == 0 or step == steps - 1:
            snapshot = {
                "policy": policy, "step": step, "total_steps": steps,
                "total_reward": round(total_r, 1),
                "no_wait_pct": round(100 * no_wait / (step + 1), 1),
                "agent_stats": agent.stats(),
                **env.snapshot(),
            }
            with open(SNAPSHOT_OUT, "w") as f:
                json.dump(snapshot, f, indent=2)
            print(f"  step {step+1}/{steps}  reward={reward:+.1f}  "
                  f"cumulative={total_r:+.0f}  no-wait={round(100*no_wait/(step+1))}%")

        state = ns
        if done:
            break

    with open(HISTORY_OUT, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nDone — no-wait rate: {round(100*no_wait/len(history))}%")
    print(f"Snapshot → {SNAPSHOT_OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps",    type=int,  default=300)
    p.add_argument("--no-model", action="store_true")
    args = p.parse_args()
    simulate(steps=args.steps, use_model=not args.no_model)
