import random

# ===================== EV FUNCTIONS =====================

def compute_energy(ev):
    available = (ev["battery"] / 100) * ev["capacity"]
    required = ev["distance"] / ev["mileage"]
    ev["energy_required"] = max(0, required - available)


def create_random_ev():
    ev = {
        "battery": random.randint(10, 80),
        "capacity": 60,
        "distance": random.randint(20, 200),
        "mileage": random.uniform(4, 6),
        "urgency": random.randint(1, 5),
        "energy_required": 0
    }
    compute_energy(ev)
    return ev


def manual_ev_input():
    ev = {}
    ev["battery"] = int(input("Battery % (0-100): "))
    ev["capacity"] = float(input("Battery capacity (kWh): "))
    ev["distance"] = float(input("Distance to travel (km): "))
    ev["mileage"] = float(input("Mileage (km/kWh): "))
    ev["urgency"] = int(input("Urgency (1-5): "))
    compute_energy(ev)
    return ev


# ===================== ENVIRONMENT =====================

def create_env():
    return {
        "time": 0,
        "slots": 4,
        "grid_capacity": 50,
        "charging": [],
        "queue": [],
        "price_level": 0
    }


def reset_env(env):
    env["time"] = 0
    env["charging"].clear()
    env["queue"].clear()

    for _ in range(3):
        env["queue"].append(create_random_ev())

    return get_state(env)


def get_state(env):
    return (
        len(env["charging"]),
        min(len(env["queue"]), 3),
        env["price_level"]
    )


def step_env(env, action):
    reward = 0
    done = False

    env["price_level"] = random.choice([0, 1, 2])

    if random.random() < 0.3:
        env["queue"].append(create_random_ev())

    while len(env["charging"]) < env["slots"] and env["queue"]:
        env["charging"].append(env["queue"].pop(0))

    power_used = 0

    for ev in env["charging"]:
        if action == 0:  # slow
            ev["energy_required"] -= 3
            power_used += 3

        elif action == 1:  # medium
            ev["energy_required"] -= 7
            power_used += 7

        elif action == 2 and ev["urgency"] >= 4:  # fast urgent
            ev["energy_required"] -= 22
            power_used += 22

    if power_used > env["grid_capacity"]:
        reward -= 50

    completed = []
    for ev in env["charging"]:
        if ev["energy_required"] <= 0:
            completed.append(ev)

    for ev in completed:
        env["charging"].remove(ev)
        reward += 10

    reward -= len(env["queue"])

    env["time"] += 1
    if env["time"] >= 96:
        done = True

    return get_state(env), reward, done


# ===================== AGENT =====================

def init_agent():
    return {
        "Q": {},
        "alpha": 0.1,
        "gamma": 0.95,
        "epsilon": 1.0
    }


def choose_action(agent, state, action_size):
    if random.random() < agent["epsilon"]:
        return random.randint(0, action_size - 1)

    q_vals = []
    for a in range(action_size):
        q_vals.append(agent["Q"].get((state, a), 0))

    return q_vals.index(max(q_vals))


def update_q(agent, state, action, reward, next_state, action_size):
    max_next = max(
        agent["Q"].get((next_state, a), 0)
        for a in range(action_size)
    )

    old_q = agent["Q"].get((state, action), 0)

    agent["Q"][(state, action)] = old_q + agent["alpha"] * (
        reward + agent["gamma"] * max_next - old_q
    )


# ===================== TRAIN =====================

def train_agent(env, agent, episodes=300):
    for ep in range(episodes):
        state = reset_env(env)
        done = False
        total_reward = 0

        while not done:
            action = choose_action(agent, state, 3)
            next_state, reward, done = step_env(env, action)
            update_q(agent, state, action, reward, next_state, 3)
            state = next_state
            total_reward += reward

        agent["epsilon"] *= 0.995

        if ep % 50 == 0:
            print("Episode:", ep, "Reward:", total_reward)

    print("Training finished!\n")


# ===================== TEST =====================

def test_agent(env, agent, episodes=5):
    print("\n--- TEST MODE ---")
    agent["epsilon"] = 0.0

    for ep in range(episodes):
        state = reset_env(env)
        done = False
        total_reward = 0

        while not done:
            action = choose_action(agent, state, 3)
            next_state, reward, done = step_env(env, action)
            state = next_state
            total_reward += reward

        print("Test Episode", ep, "Reward:", total_reward)


# ===================== MANUAL MODE =====================

def manual_test(env, agent):
    print("\n--- MANUAL TEST MODE ---")
    agent["epsilon"] = 0.0

    env["charging"].clear()
    env["queue"].clear()
    env["time"] = 0

    steps = int(input("Number of time steps: "))

    for t in range(steps):
        print("\nTime step:", t)

        add = input("Add EV? (y/n): ")
        if add.lower() == "y":
            env["queue"].append(manual_ev_input())

        while len(env["charging"]) < env["slots"] and env["queue"]:
            env["charging"].append(env["queue"].pop(0))

        state = get_state(env)
        action = choose_action(agent, state, 3)

        print("Agent Action:", action, "(0=Slow, 1=Medium, 2=Fast Urgent)")

        _, reward, _ = step_env(env, action)

        print("Reward:", reward)
        print("Charging:", len(env["charging"]))
        print("Waiting:", len(env["queue"]))


# ===================== MAIN =====================

env = create_env()
agent = init_agent()

print("Choose mode:")
print("1 - Train")
print("2 - Test")
print("3 - Manual Test")

choice = int(input("Enter choice: "))

if choice == 1:
    train_agent(env, agent)

elif choice == 2:
    train_agent(env, agent)
    test_agent(env, agent)

elif choice == 3:
    train_agent(env, agent)
    manual_test(env, agent)

else:
    print("Invalid choice")