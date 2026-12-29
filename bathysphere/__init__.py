# Modified from the original Bathysphere (2026-12), see CHANGES.md.
"""Bathysphere v3: a GPU Rocket League simulator that follows RocketSim 0.4.0, with a minimal PPO learner. A modified Bathysphere."""
from .sim import Sim, State, make_sim, pack_states
from .env import Env, DefaultObs, DefaultReward, LookupTableAction
from .ppo import PPO, PPOConfig

__version__ = "0.1.0+v3"
