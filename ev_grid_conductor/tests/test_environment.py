import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from environment.grid_env import EVGridEnv, Vehicle, Station, distance_km, electricity_price, compute_reward
from data.stations import STATIONS


class TestDistance(unittest.TestCase):
    def test_same_point_is_zero(self):
        self.assertAlmostEqual(distance_km(13.05, 80.25, 13.05, 80.25), 0.0, places=3)

    def test_known_route(self):
        d = distance_km(13.0454, 80.2572, 13.0403, 80.2451)
        self.assertGreater(d, 0.5)
        self.assertLess(d, 3.0)


class TestPricing(unittest.TestCase):
    def test_evening_peak_costs_more(self):
        self.assertGreater(electricity_price(18, 50), electricity_price(2, 50))

    def test_stressed_grid_costs_more(self):
        self.assertGreater(electricity_price(12, 90), electricity_price(12, 30))


class TestVehicle(unittest.TestCase):
    def test_battery_in_range(self):
        for _ in range(20):
            v = Vehicle(8)
            self.assertGreaterEqual(v.battery_pct, 10)
            self.assertLessEqual(v.battery_pct, 65)

    def test_can_always_reach_zero_distance(self):
        self.assertTrue(Vehicle(8).can_reach(0))

    def test_cannot_reach_far_on_low_battery(self):
        v = Vehicle(8)
        v.battery_kwh = 2.0
        self.assertFalse(v.can_reach(500))


class TestStation(unittest.TestCase):
    def test_starts_full(self):
        s = Station(STATIONS[0])
        self.assertEqual(s.slots_free, s.total_slots)

    def test_24h_station_always_open(self):
        s = Station(STATIONS[0])
        for h in range(24):
            self.assertTrue(s.is_open(h))

    def test_restricted_hours_station(self):
        s = Station(STATIONS[4])  # EV Charge Partners — not 24h
        self.assertFalse(s.is_open(23))
        self.assertTrue(s.is_open(12))


class TestReward(unittest.TestCase):
    def test_no_wait_gives_positive(self):
        r, _ = compute_reward(0, False, 0, 0, 6.0, True)
        self.assertGreater(r, 0)

    def test_long_wait_gives_negative(self):
        r, _ = compute_reward(60, False, 0, 0, 6.0, True)
        self.assertLess(r, 0)

    def test_overload_is_worse(self):
        r_ok, _ = compute_reward(0, False, 0, 0, 6.0, True)
        r_ol, _ = compute_reward(0, True,  0, 0, 6.0, True)
        self.assertGreater(r_ok, r_ol)

    def test_unreachable_is_penalised(self):
        r_ok, _ = compute_reward(0, False, 0, 0, 6.0, True)
        r_no, _ = compute_reward(0, False, 0, 0, 6.0, False)
        self.assertGreater(r_ok, r_no)


class TestEnvironment(unittest.TestCase):
    def setUp(self):
        self.env = EVGridEnv(seed=0)

    def test_state_is_correct_length(self):
        state, _ = self.env.reset()
        self.assertEqual(len(state), self.env.state_size)

    def test_action_count(self):
        self.assertEqual(self.env.action_size, len(STATIONS))

    def test_step_works(self):
        state, _ = self.env.reset()
        ns, reward, done, info, _ = self.env.step(0)
        self.assertEqual(len(ns), self.env.state_size)
        self.assertIsInstance(reward, float)

    def test_grid_load_stays_bounded(self):
        self.env.reset()
        for _ in range(50):
            self.env.step(0)
        for s in self.env.stations:
            self.assertGreaterEqual(s.grid_load, 0)
            self.assertLessEqual(s.grid_load, 100)

    def test_snapshot_is_json_safe(self):
        import json
        self.env.reset()
        json.dumps(self.env.snapshot())


if __name__ == "__main__":
    unittest.main(verbosity=2)
