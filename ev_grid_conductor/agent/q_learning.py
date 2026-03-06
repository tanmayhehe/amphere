import random
import json
from collections import defaultdict
from typing import List, Tuple


def _bin(value, edges):
    for i, e in enumerate(edges):
        if value < e:
            return i
    return len(edges)


def state_to_key(state: List[float], n_stations: int) -> str:
    """
    Convert the continuous state vector into a string key for the Q-table.

    We can't use a 63-float list as a dict key directly, so we round each
    value into a bucket (bin) first. For example, grid_load of 0.73 becomes
    bin 2 (out of 4 bins), and battery 0.35 becomes bin 1.
    """
    parts = []
    for i in range(n_stations):
        b = i * 5
        parts.append(_bin(state[b],     [0.25, 0.50, 0.75]))       # slots
        parts.append(_bin(state[b + 1], [0.40, 0.65, 0.80, 0.90])) # grid load
        parts.append(_bin(state[b + 2], [0.10, 0.30, 0.60]))        # queue
        parts.append(_bin(state[b + 3], [0.40, 0.60, 0.80]))        # price
        parts.append(int(round(state[b + 4])))                       # is_open

    vb = n_stations * 5
    parts.append(_bin(state[vb],     [0.20, 0.40, 0.60, 0.80]))     # battery
    parts.append(_bin(state[vb + 1], [0.20, 0.40, 0.60]))            # range
    parts.append(int(round(state[vb + 2] * 2)))                      # urgency

    for i in range(n_stations):
        parts.append(_bin(state[vb + 3 + i], [0.15, 0.35, 0.60]))   # distance

    return "|".join(map(str, parts))


class QLearningAgent:
    """
    Learns to route EVs to the best charging station through trial and error.

    How it works:
      - It keeps a table of "Q-values" — one number per (situation, action) pair.
      - A high Q-value means "this station is a good choice in this situation".
      - After each decision it updates the Q-value based on the reward received.
      - Over thousands of steps, the table gets better and the agent routes smarter.

    Exploration vs exploitation:
      - epsilon controls how often the agent tries something random (explores)
        vs picks the best known option (exploits).
      - It starts high (30% random) and decays to 5% as training progresses.
    """

    def __init__(self, n_stations, alpha=0.15, gamma=0.92,
                 epsilon=0.30, eps_min=0.05, eps_decay=0.9975, seed=42):
        random.seed(seed)
        self.n          = n_stations
        self.alpha      = alpha      # learning rate
        self.gamma      = gamma      # how much future rewards matter
        self.epsilon    = epsilon    # exploration rate
        self.eps_min    = eps_min
        self.eps_decay  = eps_decay

        self.q = defaultdict(lambda: defaultdict(float))

        self.total_steps    = 0
        self.total_episodes = 0
        self.ep_rewards     = []

    def choose_action(self, state: List[float]) -> Tuple[int, str]:
        """Pick a station. Random epsilon% of the time, best otherwise."""
        key = state_to_key(state, self.n)
        if random.random() < self.epsilon:
            return random.randint(0, self.n - 1), key
        best = max(range(self.n), key=lambda a: self.q[key][a])
        return best, key

    def learn(self, key: str, action: int, reward: float, next_state: List[float]):
        """Update Q-value using the Bellman equation."""
        next_key  = state_to_key(next_state, self.n)
        max_next  = max(self.q[next_key][a] for a in range(self.n))
        current   = self.q[key][action]
        self.q[key][action] = current + self.alpha * (reward + self.gamma * max_next - current)
        self.total_steps += 1
        self.ep_rewards.append(reward)

    def end_episode(self, total_reward):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)
        self.total_episodes += 1

    def save(self, path):
        data = {
            "meta": {
                "n_stations": self.n, "alpha": self.alpha, "gamma": self.gamma,
                "epsilon": self.epsilon, "eps_min": self.eps_min,
                "eps_decay": self.eps_decay, "total_steps": self.total_steps,
                "total_episodes": self.total_episodes,
            },
            "q_table": {k: dict(v) for k, v in self.q.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"[Agent] Saved → {path}  ({len(self.q):,} states)")

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        m = data["meta"]
        agent = cls(m["n_stations"], m["alpha"], m["gamma"],
                    m["epsilon"], m["eps_min"], m["eps_decay"])
        agent.total_steps    = m["total_steps"]
        agent.total_episodes = m["total_episodes"]
        for k, actions in data["q_table"].items():
            for a, v in actions.items():
                agent.q[k][int(a)] = v
        print(f"[Agent] Loaded ← {path}  ({len(agent.q):,} states)")
        return agent

    def stats(self):
        recent = self.ep_rewards[-50:] if self.ep_rewards else [0]
        return {
            "episodes":   self.total_episodes,
            "steps":      self.total_steps,
            "epsilon":    round(self.epsilon, 4),
            "q_states":   len(self.q),
            "avg_reward": round(sum(recent) / len(recent), 2),
        }
