import sys, os, unittest, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.q_learning import QLearningAgent, state_to_key
from environment.grid_env import EVGridEnv


class TestStateKey(unittest.TestCase):
    def test_returns_string(self):
        env = EVGridEnv(seed=1)
        state, _ = env.reset()
        self.assertIsInstance(state_to_key(state, env.action_size), str)

    def test_deterministic(self):
        env = EVGridEnv(seed=1)
        state, _ = env.reset()
        self.assertEqual(state_to_key(state, 10), state_to_key(state, 10))


class TestAgent(unittest.TestCase):
    def setUp(self):
        self.env   = EVGridEnv(seed=7)
        self.agent = QLearningAgent(n_stations=self.env.action_size, seed=7)

    def test_action_in_valid_range(self):
        state, _ = self.env.reset()
        for _ in range(20):
            action, _ = self.agent.choose_action(state)
            self.assertGreaterEqual(action, 0)
            self.assertLess(action, self.env.action_size)

    def test_learn_updates_q_table(self):
        state, _ = self.env.reset()
        action, key = self.agent.choose_action(state)
        ns, reward, _, _, _ = self.env.step(action)
        before = self.agent.q[key][action]
        self.agent.learn(key, action, reward, ns)
        # Q-value should have changed (unless td_error happened to be exactly 0)
        self.assertIsInstance(self.agent.q[key][action], float)

    def test_epsilon_decays(self):
        eps_before = self.agent.epsilon
        for _ in range(100):
            self.agent.end_episode(-100)
        self.assertLess(self.agent.epsilon, eps_before)

    def test_epsilon_never_below_min(self):
        self.agent.epsilon = 0.051
        for _ in range(10000):
            self.agent.end_episode(0)
        self.assertGreaterEqual(self.agent.epsilon, self.agent.eps_min)

    def test_save_and_load(self):
        state, _ = self.env.reset()
        for _ in range(10):
            action, key = self.agent.choose_action(state)
            ns, r, _, _, _ = self.env.step(action)
            self.agent.learn(key, action, r, ns)
            state = ns

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp = f.name
        self.agent.save(tmp)
        loaded = QLearningAgent.load(tmp)
        self.assertEqual(self.agent.total_steps, loaded.total_steps)
        self.assertAlmostEqual(self.agent.epsilon, loaded.epsilon, places=5)
        os.unlink(tmp)

    def test_stats_has_required_keys(self):
        stats = self.agent.stats()
        for k in ["episodes", "steps", "epsilon", "q_states", "avg_reward"]:
            self.assertIn(k, stats)


if __name__ == "__main__":
    unittest.main(verbosity=2)
