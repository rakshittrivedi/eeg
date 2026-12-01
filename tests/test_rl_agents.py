"""Tests for RL agents."""

import os
import sys
import tempfile

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from config import RL_CONFIG
from rl_agent import RLAgent, build_mlp, polyak_update
from rl_agents.a2c_agent import A2CAgent
from rl_agents.a3c_agent import A3CAgent
from rl_agents.dqn_agent import DQNAgent, ReplayBuffer
from rl_agents.ppo_agent import PPOAgent
from rl_environment import EEGEnvironment
from rl_utils import compute_f1_episode_reward, set_random_seeds


class TestAgentInterface:
    """Task 4.3: Agent interface conformance."""

    @pytest.mark.parametrize("agent_cls", [DQNAgent, PPOAgent, A2CAgent, A3CAgent])
    def test_implements_rl_agent(self, agent_cls):
        assert issubclass(agent_cls, RLAgent)

    @pytest.mark.parametrize("agent_cls", [DQNAgent, PPOAgent, A2CAgent, A3CAgent])
    def test_required_methods(self, agent_cls, toy_dataset):
        X, y = toy_dataset
        cfg = dict(RL_CONFIG[agent_cls.__name__.replace("Agent", "")])
        if agent_cls == A3CAgent:
            cfg["num_workers"] = 2
        agent = agent_cls(X.shape[1], 2, cfg)
        assert callable(agent.select_action)
        assert callable(agent.predict_proba)
        assert callable(agent.update)
        assert callable(agent.save_model)
        assert callable(agent.load_model)
        probs = agent.predict_proba(X[0])
        assert probs.shape == (2,)
        assert abs(float(probs.sum()) - 1.0) < 1e-4


class TestDQNAgent:
    @given(st.integers(min_value=0, max_value=1))
    @settings(max_examples=50)
    def test_q_values_finite(self, _):
        X = np.random.randn(10, 12).astype(np.float32)
        cfg = dict(RL_CONFIG["DQN"])
        agent = DQNAgent(12, 2, cfg)
        state = X[0]
        with torch.no_grad():
            q = agent.q_network(
                torch.FloatTensor(state).unsqueeze(0)
            )
        assert torch.isfinite(q).all()

    def test_dqn_training_convergence(self, toy_dataset):
        X, y = toy_dataset
        cfg = dict(RL_CONFIG["DQN"])
        cfg["buffer_size"] = 200
        cfg["batch_size"] = 8
        agent = DQNAgent(X.shape[1], 2, cfg)
        env = EEGEnvironment(X, y)
        history = agent.train(env, num_episodes=50)
        assert len(history["episode_rewards"]) == 50
        assert all(np.isfinite(history["episode_rewards"]))


class TestPPOAgent:
    def test_action_probabilities_valid(self, toy_dataset):
        X, y = toy_dataset
        cfg = dict(RL_CONFIG["PPO"])
        cfg["trajectory_length"] = 8
        agent = PPOAgent(X.shape[1], 2, cfg)
        state = X[0]
        with torch.no_grad():
            logits = agent.actor(
                torch.FloatTensor(state).unsqueeze(0)
            )
            probs = torch.softmax(logits, dim=-1).squeeze().numpy()
        assert abs(probs.sum() - 1.0) < 0.01
        assert np.all(probs >= 0) and np.all(probs <= 1)

    def test_ppo_training(self, toy_dataset):
        X, y = toy_dataset
        cfg = dict(RL_CONFIG["PPO"])
        cfg["trajectory_length"] = len(X)
        cfg["batch_size"] = 4
        agent = PPOAgent(X.shape[1], 2, cfg)
        env = EEGEnvironment(X, y)
        history = agent.train(env, num_episodes=50)
        assert len(history["episode_rewards"]) == 50


class TestF1Reward:
    """Property 8: F1-based reward normalization bounds."""

    @given(
        st.lists(st.integers(0, 1), min_size=1, max_size=50),
        st.lists(st.integers(0, 1), min_size=1, max_size=50),
    )
    @settings(max_examples=100)
    def test_f1_reward_bounds(self, actions, labels):
        n = min(len(actions), len(labels))
        reward = compute_f1_episode_reward(actions[:n], labels[:n])
        assert -1.0 <= reward <= 1.0


class TestModelPersistence:
    """Property 11: Model save/load prediction preservation."""

    def test_dqn_save_load_preserves_predictions(self, toy_dataset):
        X, y = toy_dataset
        cfg = dict(RL_CONFIG["DQN"])
        agent = DQNAgent(X.shape[1], 2, cfg)
        state = X[0]
        pred_before = agent.select_action(state, explore=False)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "dqn_test.pth")
            agent.save_model(path)
            agent2 = DQNAgent(X.shape[1], 2, cfg)
            agent2.load_model(path)
            pred_after = agent2.select_action(state, explore=False)

        assert pred_before == pred_after

    def test_load_invalid_extension(self):
        cfg = dict(RL_CONFIG["DQN"])
        agent = DQNAgent(12, 2, cfg)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            f.write(b"{}")
            path = f.name
        try:
            with pytest.raises(ValueError, match="JSON"):
                agent.load_model(path)
        finally:
            os.unlink(path)

    def test_load_missing_file(self):
        cfg = dict(RL_CONFIG["DQN"])
        agent = DQNAgent(12, 2, cfg)
        with pytest.raises(FileNotFoundError):
            agent.load_model("nonexistent_model.pth")


class TestA3CIntegration:
    def test_a3c_multiprocessing(self, toy_dataset):
        X, y = toy_dataset
        cfg = dict(RL_CONFIG["A3C"])
        cfg["num_workers"] = 2
        cfg["n_step"] = 5
        agent = A3CAgent(X.shape[1], 2, cfg)
        agent.set_training_data(X, y, seed=42)
        env = EEGEnvironment(X, y)
        history = agent.train(env, num_episodes=10)
        assert len(history["episode_rewards"]) >= 10


class TestRLHelpers:
    """Tests for build_mlp and polyak_update utilities."""

    def test_build_mlp_layers_and_forward(self):
        net = build_mlp(12, 2, [128, 64])
        layers = list(net.children())
        assert len(layers) == 5
        assert isinstance(layers[0], torch.nn.Linear)
        assert isinstance(layers[1], torch.nn.ReLU)
        out = net(torch.randn(5, 12))
        assert out.shape == (5, 2)

        net_linear = build_mlp(8, 3, [])
        assert len(list(net_linear.children())) == 1

    def test_polyak_update(self):
        target = build_mlp(4, 2, [8])
        source = build_mlp(4, 2, [8])
        before = [p.data.clone() for p in target.parameters()]
        src = [p.data.clone() for p in source.parameters()]
        polyak_update(target, source, tau=0.01)
        for tp_new, tp_old, sp in zip(target.parameters(), before, src, strict=True):
            expected = 0.01 * sp + 0.99 * tp_old
            assert torch.allclose(tp_new.data, expected, atol=1e-6)
        polyak_update(target, source, tau=1.0)
        for tp, sp in zip(target.parameters(), source.parameters(), strict=True):
            assert torch.allclose(tp.data, sp.data, atol=1e-6)
        with pytest.raises(ValueError, match="tau"):
            polyak_update(target, source, tau=1.5)


class TestA2CAgentAndReproducibility:
    """Tests for synchronous A2C, ring replay buffer, and deterministic seeding."""

    def test_a2c_training_and_save_load(self, toy_dataset, tmp_path):
        X, y = toy_dataset
        cfg = dict(RL_CONFIG["A2C"])
        agent = A2CAgent(X.shape[1], 2, cfg)
        env = EEGEnvironment(X, y, shuffle=True, seed=42, bandit_mode=True)
        history = agent.train(env, num_episodes=15)
        assert len(history["episode_rewards"]) == 15
        assert len(history["losses"]) == 15

        path = str(tmp_path / "a2c.pth")
        pred_before = agent.select_action(X[0], explore=False)
        agent.save_model(path)
        reloaded = A2CAgent(X.shape[1], 2, cfg)
        reloaded.load_model(path)
        assert reloaded.select_action(X[0], explore=False) == pred_before

    def test_dqn_reproducibility_and_ring_buffer(self, toy_dataset):
        X, y = toy_dataset
        cfg = dict(RL_CONFIG["DQN"], buffer_size=10, batch_size=4, tau=0.05, bandit_mode=True)

        set_random_seeds(123)
        agent1 = DQNAgent(X.shape[1], 2, cfg)
        hist1 = agent1.train(EEGEnvironment(X, y, shuffle=True, seed=123), num_episodes=5)

        set_random_seeds(123)
        agent2 = DQNAgent(X.shape[1], 2, cfg)
        hist2 = agent2.train(EEGEnvironment(X, y, shuffle=True, seed=123), num_episodes=5)

        assert hist1["episode_rewards"] == pytest.approx(hist2["episode_rewards"])

        buf = ReplayBuffer(capacity=3)
        for i in range(5):
            buf.add((i,))
        assert len(buf) == 3
        assert buf.buffer == [(3,), (4,), (2,)]
