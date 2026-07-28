"""Tests for RL configuration validation."""

import sys
import os

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rl_agent import RLAgent
from rl_agents.dqn_agent import DQNAgent
from rl_utils import validate_gamma, validate_rl_config
from config import RL_CONFIG


class TestGammaValidation:
    """Property 1: Configuration discount factor validation."""

    @given(st.floats(min_value=-10, max_value=0, allow_nan=False))
    @settings(max_examples=100)
    def test_gamma_non_positive_rejected(self, gamma):
        with pytest.raises(ValueError, match="0 < .* < 1"):
            validate_gamma(gamma)

    @given(st.floats(min_value=1, max_value=10, allow_nan=False))
    @settings(max_examples=100)
    def test_gamma_gte_one_rejected(self, gamma):
        with pytest.raises(ValueError, match="0 < .* < 1"):
            validate_gamma(gamma)

    def test_gamma_zero_rejected(self):
        with pytest.raises(ValueError):
            validate_gamma(0)

    @given(st.floats(min_value=0.001, max_value=0.999))
    @settings(max_examples=100)
    def test_valid_gamma_accepted(self, gamma):
        result = validate_gamma(gamma)
        assert 0 < result < 1

    def test_agent_init_rejects_invalid_gamma(self):
        cfg = dict(RL_CONFIG["DQN"])
        cfg["gamma"] = 1.5
        with pytest.raises(ValueError, match="gamma"):
            DQNAgent(12, 2, cfg)

    def test_validate_rl_config_accepts_default(self):
        validate_rl_config(RL_CONFIG)

    def test_validate_rl_config_missing_key(self):
        bad = dict(RL_CONFIG)
        del bad["DQN"]
        with pytest.raises(KeyError, match="DQN"):
            validate_rl_config(bad)
