import math
import random
from typing import List, Tuple

from data.stations import STATIONS, get_tariff

GRID_LIMIT     = 85.0   # % — above this is an overload
BATTERY_KWH    = 40.0   # kWh — standard EV battery (Tata Nexon)
KWH_PER_KM     = 0.175  # energy consumption per km
CHARGE_BUFFER  = 0.15   # extra 15% charge as safety margin


def distance_km(lat1, lng1, lat2, lng2):
    """Straight-line distance between two GPS points in km."""
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def electricity_price(hour, grid_load):
    """₹/kWh — TANGEDCO base rate + premium when grid is stressed."""
    base = get_tariff(hour)["base_rate"]
    premium = 1.35 if grid_load > 80 else 1.15 if grid_load > 65 else 1.0
    return round(base * premium, 2)


class Station:
    """One charging station — holds both its fixed info and live state."""

    def __init__(self, cfg, hour=8):
        self.id           = cfg["id"]
        self.name         = cfg["name"]
        self.operator     = cfg["operator"]
        self.area         = cfg["area"]
        self.lat          = cfg["lat"]
        self.lng          = cfg["lng"]
        self.total_slots  = cfg["total_slots"]
        self.fast_charger = cfg["fast_charger"]
        self.max_kw       = cfg["max_kw"]
        self.rating       = cfg["rating"]
        self.open_24h     = cfg["open_24h"]

        # Live state — changes every step
        self.slots_free   = cfg["total_slots"]
        self.grid_load    = round(random.uniform(28, 62), 1)
        self.queue        = 0
        self.price        = electricity_price(hour, self.grid_load)

        # Running totals for the dashboard
        self.cars_served  = 0
        self.energy_kwh   = 0.0
        self.revenue_inr  = 0.0
        self.overloads    = 0

    def is_open(self, hour):
        return True if self.open_24h else 10 <= int(hour) < 18

    def wait_minutes(self):
        return self.queue * (25 if self.fast_charger else 50)

    def to_dict(self):
        return {
            "id": self.id, "name": self.name, "operator": self.operator,
            "area": self.area, "lat": self.lat, "lng": self.lng,
            "total_slots": self.total_slots, "slots_free": self.slots_free,
            "fast_charger": self.fast_charger, "max_kw": self.max_kw,
            "grid_load": self.grid_load, "queue": self.queue,
            "price": self.price, "cars_served": self.cars_served,
            "energy_kwh": round(self.energy_kwh, 2),
            "revenue_inr": round(self.revenue_inr, 2),
            "overloads": self.overloads, "rating": self.rating,
        }


class Vehicle:
    """An incoming EV that needs to be routed to a charging station."""

    _count = 0

    def __init__(self, hour):
        Vehicle._count += 1
        self.id          = f"EV-{Vehicle._count:04d}"
        self.lat         = round(random.uniform(13.00, 13.09), 5)
        self.lng         = round(random.uniform(80.21, 80.29), 5)
        self.battery_pct = round(random.uniform(10, 65), 1)
        self.battery_kwh = (self.battery_pct / 100) * BATTERY_KWH
        self.dest_lat    = round(random.uniform(13.00, 13.09), 5)
        self.dest_lng    = round(random.uniform(80.21, 80.29), 5)
        self.urgency     = random.choice(["low", "medium", "high"])

    def can_reach(self, dist_km):
        return self.battery_kwh >= dist_km * KWH_PER_KM

    def kwh_needed_to_reach(self, dist_km):
        return dist_km * KWH_PER_KM * (1 + CHARGE_BUFFER)

    def to_dict(self):
        return {
            "id": self.id, "lat": self.lat, "lng": self.lng,
            "battery_pct": self.battery_pct, "urgency": self.urgency,
        }


def compute_reward(wait_min, grid_overload, overcharge_kwh, detour_km, price, can_reach):
    """
    Score the routing decision. Higher is better.

    - No wait     → +12 bonus
    - Wait        → -2.5 per minute
    - Grid safe   → +5;  overloaded → -30
    - Overcharge  → -0.4 per unnecessary kWh
    - Detour      → -0.15 per extra km
    - Cheap price → up to +9 bonus
    - Can't reach → -20 penalty
    """
    r = 0.0
    r += 12.0 if wait_min == 0 else -(wait_min * 2.5)
    r += -30.0 if grid_overload else 5.0
    r -= overcharge_kwh * 0.4
    r -= detour_km * 0.15
    r += max(0.0, 12.0 - price) * 1.5
    r += -20.0 if not can_reach else 0.0
    breakdown = {
        "wait": 12.0 if wait_min == 0 else -(wait_min * 2.5),
        "grid": -30.0 if grid_overload else 5.0,
        "overcharge": -(overcharge_kwh * 0.4),
        "detour": -(detour_km * 0.15),
        "price": max(0.0, 12.0 - price) * 1.5,
        "reachability": -20.0 if not can_reach else 0.0,
    }
    return round(r, 3), breakdown


class EVGridEnv:
    """
    The simulation environment.

    At each step:
      1. A vehicle arrives somewhere in Chennai with a random battery level.
      2. The agent picks a station (action = station index 0–9).
      3. The environment calculates what happens: wait time, grid impact, cost.
      4. A reward is returned.
      5. Station states drift slightly (grid load fluctuates, cars finish charging).

    The agent's job is to learn — over thousands of these steps — which station
    to pick for a given situation to maximise reward.
    """

    def __init__(self, seed=42):
        random.seed(seed)
        self.hour      = 8.0
        self.step_num  = 0
        self.episode   = 0
        self.stations  = []
        self._init_stations()

    def _init_stations(self):
        self.stations = [Station(cfg, int(self.hour)) for cfg in STATIONS]

    def reset(self):
        """Start a new episode. Returns (state_vector, vehicle)."""
        self.hour     = float(random.randint(6, 22))
        self.step_num = 0
        self.episode += 1
        self._init_stations()
        v = Vehicle(int(self.hour))
        return self._state(v), v

    def step(self, action: int):
        """
        Route the next vehicle to station[action].
        Returns (next_state, reward, done, info, next_vehicle).
        """
        v       = Vehicle(int(self.hour))
        station = self.stations[action]

        dist            = distance_km(v.lat, v.lng, station.lat, station.lng)
        can_reach       = v.can_reach(dist)
        dist_to_dest    = distance_km(station.lat, station.lng, v.dest_lat, v.dest_lng)
        kwh_needed      = max(0.0, min(
            v.kwh_needed_to_reach(dist_to_dest),
            BATTERY_KWH * 0.8
        ) - v.battery_kwh)

        wait            = station.wait_minutes() if station.slots_free == 0 else 0.0
        grid_ol         = (station.grid_load + station.max_kw * 0.05) > GRID_LIMIT
        overcharge      = max(0.0, kwh_needed - v.kwh_needed_to_reach(dist_to_dest))

        # How much extra distance vs the nearest open alternative?
        open_others = [s for s in self.stations if s.slots_free > 0 and s.id != station.id]
        nearest_alt = min((distance_km(v.lat, v.lng, s.lat, s.lng) for s in open_others), default=dist)
        detour      = max(0.0, dist - nearest_alt)

        reward, breakdown = compute_reward(wait, grid_ol, overcharge, detour, station.price, can_reach)

        # Update the station
        s = self.stations[action]
        if s.slots_free > 0:
            s.slots_free  -= 1
            s.cars_served += 1
            s.energy_kwh  += kwh_needed
            s.revenue_inr += round(kwh_needed * s.price, 2)
        else:
            s.queue += 1
        if grid_ol:
            s.overloads += 1

        self._drift()
        self.hour     = (self.hour + 1 / 12) % 24
        self.step_num += 1

        info = {
            "step": self.step_num, "hour": round(self.hour, 2),
            "vehicle": v.to_dict(), "station_id": station.id,
            "station_area": station.area, "dist_km": round(dist, 2),
            "kwh_charged": round(kwh_needed, 2), "wait_min": round(wait, 1),
            "reward": reward, "reward_breakdown": breakdown,
            "grid_overload": grid_ol, "can_reach": can_reach,
            "stations": [s.to_dict() for s in self.stations],
        }

        nv   = Vehicle(int(self.hour))
        done = self.step_num >= 500
        return self._state(nv), reward, done, info, nv

    def _state(self, v: Vehicle) -> List[float]:
        """Build the 63-number state vector the agent reads."""
        state = []
        for s in self.stations:
            state += [
                s.slots_free / s.total_slots,
                s.grid_load / 100.0,
                min(s.queue, 10) / 10.0,
                s.price / 15.0,
                1.0 if s.is_open(self.hour) else 0.0,
            ]
        state += [
            v.battery_pct / 100.0,
            min((v.battery_kwh / KWH_PER_KM), 250) / 250,
            {"low": 0.0, "medium": 0.5, "high": 1.0}[v.urgency],
        ]
        for s in self.stations:
            state.append(min(distance_km(v.lat, v.lng, s.lat, s.lng), 20) / 20)
        return state

    def _drift(self):
        """Nudge every station's grid load slightly and free up slots randomly."""
        for s in self.stations:
            s.grid_load = round(min(100, max(10, s.grid_load + random.gauss(0, 2.5))), 1)
            s.price     = electricity_price(int(self.hour), s.grid_load)
            if s.slots_free < s.total_slots and random.random() < 0.35:
                s.slots_free = min(s.total_slots, s.slots_free + 1)
            if s.queue > 0 and random.random() < 0.25:
                s.queue -= 1

    def snapshot(self):
        return {"hour": round(self.hour, 2), "step": self.step_num,
                "episode": self.episode,
                "stations": [s.to_dict() for s in self.stations]}

    @property
    def state_size(self):
        return len(STATIONS) * 5 + 3 + len(STATIONS)

    @property
    def action_size(self):
        return len(STATIONS)
