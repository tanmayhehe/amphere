# EV Grid Conductor

An AI agent that learns to route electric vehicles to the best available charging station in Chennai. It uses **Q-Learning** — a reinforcement learning technique where the agent improves by trial and error, earning rewards for good decisions and penalties for bad ones.

The inspiration is Tesla's navigation system, which calculates where to charge and how much charge you need before you even start driving. This project does the same for a shared public network.

---

## What it does

When an EV arrives somewhere in Chennai with a partial battery, the agent looks at all 10 charging stations and picks the best one to route the car to. "Best" means:

- The station has a free slot (or a short queue)
- The grid at that station isn't overloaded
- The car can actually reach it on its current battery
- It charges only what's needed to reach the destination — not necessarily to 100%
- The electricity price is reasonable (cheaper at night, expensive during evening rush)

The agent learns all of this through 60,000+ simulated routing decisions.

---

## Project structure

```
ev_grid_conductor/
├── data/
│   └── stations.py          Real data for 10 Chennai stations + TANGEDCO pricing
├── environment/
│   └── grid_env.py          The simulation — stations, vehicles, reward function
├── agent/
│   └── q_learning.py        The learning agent — Q-table, training, save/load
├── scripts/
│   ├── train.py             Run this to train the agent
│   └── simulate.py          Run the trained agent, export results for dashboard
├── tests/
│   ├── test_environment.py  19 tests for the simulation
│   └── test_agent.py         8 tests for the agent
├── models/
│   ├── agent.json           Trained Q-table (generated after training)
│   └── metrics.json         Per-episode training stats
└── web/
    └── templates/
        └── dashboard.html   Interactive dashboard — open in any browser
```

---

## How to run

```bash
# 1. Train the agent (~15 seconds)
python scripts/train.py --episodes 300

# 2. Run the trained agent and export results for the dashboard
python scripts/simulate.py --steps 300

# 3. Open the dashboard in your browser (no server needed)
#    Just double-click dashboard.html or drag it into Chrome/Firefox

# 4. Run the tests
python -m unittest discover tests -v
```

To train longer for better results:
```bash
python scripts/train.py --episodes 1000 --resume models/agent.json
```

---

## How the learning works

### The environment

The simulation runs in steps. Each step, a car appears somewhere in Chennai with a random battery level. The agent picks a station. The environment then figures out:

- Can the car reach that station on its current battery?
- Is there a free slot, or will it have to wait in a queue?
- How stressed is the grid at that station right now?
- How much does it cost to charge there?

Then it gives the agent a score (reward) and moves on to the next car.

Between steps the environment drifts — grid loads fluctuate, cars finish charging and free up slots, the clock advances 5 minutes. This keeps things realistic and unpredictable.

### The agent

The agent keeps a **Q-table** — a big dictionary mapping (situation → station → expected reward). Initially everything is 0 and the agent picks randomly. After each decision it updates the table:

```
new_value = old_value + 0.15 × (actual_reward + future_reward - old_value)
```

Over thousands of steps the table fills in and routing decisions improve.

**Exploration vs exploitation:** The agent starts picking randomly 30% of the time to explore, then gradually reduces this to 5%. This is controlled by `epsilon`.

**State discretisation:** The environment gives the agent 63 numbers describing the current situation. To use these as a dictionary key, each number is bucketed into bins (e.g. grid load of 73% → bin 2). This keeps the Q-table a manageable size.

### The reward function

Every routing decision gets scored:

| What happened | Score |
|---|---|
| Car got an immediate slot (no wait) | +12 |
| Car had to wait in queue | −2.5 per minute |
| Grid load was fine | +5 |
| Grid was overloaded (>85%) | −30 |
| Charged more than the car needed | −0.4 per extra kWh |
| Sent the car on an unnecessary detour | −0.15 per extra km |
| Cheap off-peak electricity | up to +9 |
| Car couldn't even reach the station | −20 |

### Stations

10 real Chennai EV charging stations with actual GPS coordinates:

| ID | Area | Slots | Max kW |
|---|---|---|---|
| S01 | Teynampet | 6 | 60 |
| S02 | Nungambakkam | 8 | 60 |
| S03 | Aminjikarai | 4 | 60 |
| S04 | T. Nagar | 6 | 22 |
| S05 | Nungambakkam DPI | 8 | 50 |
| S06 | Anna Salai | 6 | 150 |
| S07 | Royapettah | 6 | 60 |
| S08 | Triplicane | 4 | 22 |
| S09 | Adyar | 10 | 100 |
| S10 | Egmore | 8 | 60 |

Electricity pricing follows TANGEDCO's time-of-use tariff: ₹5.80/kWh at night, up to ₹11.00/kWh during evening peak (5–9pm), with an extra premium when a station's grid is highly loaded.

---

## What's planned next

**Deep Q-Network (DQN)**
The current Q-table can't generalise — if it sees a situation it hasn't encountered before, it has no idea what to do. A neural network would learn patterns from experience and handle new situations much better. The environment code stays the same; only the agent changes.

**Real live data**
Grid loads and slot availability are currently simulated. The next step is connecting to real APIs — Statiq and Tata Power both expose live slot data, and TANGEDCO publishes grid load by feeder.

**Real road routing**
Distance is currently straight-line (Haversine). Actual travel time through Chennai traffic is very different, especially during rush hours. Integrating OSRM would make routing decisions much more accurate.

**Live updating dashboard**
The current dashboard reads static JSON files. A Flask server with WebSocket would let it update in real time as the simulation runs — showing cars being routed live on the map.

**Multi-agent coordination**
Right now there's one central agent controlling all routing. A more realistic setup would have each station as its own agent negotiating with its neighbours to balance load — cooperative multi-agent reinforcement learning (MARL).
