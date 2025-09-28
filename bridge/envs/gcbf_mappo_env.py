"""Gym-style wrapper around GCBF+ JAX environments for MAPPO training."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import gym
import jax
import jax.numpy as jnp
import numpy as np
from gym import spaces

from gcbfplus.env import make_env
from gcbfplus.env.base import MultiAgentEnv as JAXMultiAgentEnv
from gcbfplus.utils.typing import PRNGKey

Array = np.ndarray


@dataclass
class ObservationSpec:
    obs_dim: int
    global_dim: int


class GCBFMAPPOEnv(gym.Env):
    """Wrap a GCBF+ environment to expose vector observations for MAPPO."""

    metadata = {"render.modes": []}

    def __init__(
        self,
        env_id: str = "DoubleIntegrator",
        num_agents: int = 8,
        area_size: float = 4.0,
        max_travel: Optional[float] = None,
        n_rays: int = 32,
        seed: int = 0,
    ):
        super().__init__()
        self.env_id = env_id
        self.num_agents = num_agents
        self._n_rays = n_rays
        self._seed = seed
        self._rng: PRNGKey = jax.random.PRNGKey(seed)

        self._jax_env: JAXMultiAgentEnv = make_env(
            env_id=env_id,
            num_agents=num_agents,
            area_size=area_size,
            max_travel=max_travel,
            n_rays=n_rays,
        )
        self._graph = None
        self._steps = 0

        self.obs_spec = self._build_observation_spec()
        obs_dim = self.obs_spec.obs_dim
        global_dim = self.obs_spec.global_dim
        low = -np.inf * np.ones(obs_dim, dtype=np.float32)
        high = np.inf * np.ones(obs_dim, dtype=np.float32)
        self.observation_space: List[gym.Space] = [
            spaces.Box(low=low, high=high, dtype=np.float32) for _ in range(num_agents)
        ]

        share_low = -np.inf * np.ones(global_dim, dtype=np.float32)
        share_high = np.inf * np.ones(global_dim, dtype=np.float32)
        self.share_observation_space: List[gym.Space] = [
            spaces.Box(low=share_low, high=share_high, dtype=np.float32) for _ in range(num_agents)
        ]

        action_low, action_high = self._jax_env.action_lim()
        action_low_np = np.asarray(action_low, dtype=np.float32)
        action_high_np = np.asarray(action_high, dtype=np.float32)
        self.action_space: List[gym.Space] = [
            spaces.Box(low=action_low_np, high=action_high_np, dtype=np.float32)
            for _ in range(num_agents)
        ]

        self._last_global_obs: Optional[Array] = None

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def seed(self, seed: Optional[int] = None):
        if seed is not None:
            self._seed = seed
        self._rng = jax.random.PRNGKey(self._seed)
        return [self._seed]

    def reset(self) -> Array:
        key, self._rng = jax.random.split(self._rng)
        self._graph = self._jax_env.reset(key)
        self._steps = 0
        obs, global_obs = self._graph_to_obs(self._graph)
        self._last_global_obs = global_obs
        return obs

    def step(self, actions: Array) -> Tuple[Array, Array, Array, List[Dict]]:
        if self._graph is None:
            raise RuntimeError("Environment must be reset before stepping.")

        actions = np.asarray(actions, dtype=np.float32)
        expected_shape = (self.num_agents, self._jax_env.action_dim)
        if actions.shape != expected_shape:
            raise ValueError(f"Expected actions shape {expected_shape}, got {actions.shape}")

        next_graph, reward, cost, done_flag, info = self._jax_env.step(
            self._graph, jnp.asarray(actions), get_eval_info=True
        )
        self._graph = next_graph
        self._steps += 1

        obs, global_obs = self._graph_to_obs(next_graph)
        self._last_global_obs = global_obs

        reward_scalar = float(np.asarray(reward))
        rewards = np.full((self.num_agents,), reward_scalar, dtype=np.float32)

        cost_scalar = float(np.asarray(cost))
        costs = np.full((self.num_agents,), cost_scalar, dtype=np.float32)

        done_bool = bool(np.asarray(done_flag)) or (self._steps >= self._jax_env.max_episode_steps)
        dones = np.full((self.num_agents,), done_bool, dtype=bool)

        info_list: List[Dict] = []
        inside = info.get("inside_obstacles") if info else None
        inside_np = np.asarray(inside) if inside is not None else np.zeros((self.num_agents,), dtype=bool)
        for agent_id in range(self.num_agents):
            info_entry = {
                "safety_cost": costs[agent_id],
                "inside_obstacle": bool(inside_np[agent_id]) if inside is not None else False,
                "global_obs": global_obs.copy(),
            }
            info_list.append(info_entry)

        return obs, rewards, dones, info_list

    def close(self):
        self._graph = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _build_observation_spec(self) -> ObservationSpec:
        state_dim = self._jax_env.state_dim
        lidar_dim = 4  # lidar augmented with velocity components in env implementation
        per_agent_self = state_dim
        per_agent_goal_delta = state_dim
        per_agent_neighbors = state_dim * max(0, self.num_agents - 1)
        per_agent_lidar = lidar_dim * self._n_rays
        obs_dim = per_agent_self + per_agent_goal_delta + per_agent_neighbors + per_agent_lidar

        global_dim = state_dim * self.num_agents * 2 + lidar_dim * self._n_rays * self.num_agents
        return ObservationSpec(obs_dim=obs_dim, global_dim=global_dim)

    def _graph_to_obs(self, graph) -> Tuple[Array, Array]:
        agent_states = np.asarray(graph.type_states(type_idx=0, n_type=self.num_agents))
        goal_states = np.asarray(graph.type_states(type_idx=1, n_type=self.num_agents))
        lidar_states = np.asarray(graph.type_states(type_idx=2, n_type=self._n_rays * self.num_agents))

        obs = np.zeros((self.num_agents, self.obs_spec.obs_dim), dtype=np.float32)
        for i in range(self.num_agents):
            components: List[np.ndarray] = []
            self_state = agent_states[i]
            components.append(self_state)
            goal_delta = goal_states[i] - self_state
            components.append(goal_delta)

            if self.num_agents > 1:
                neighbors = np.delete(agent_states, i, axis=0) - self_state
                components.append(neighbors.reshape(-1))
            else:
                components.append(np.zeros(0, dtype=np.float32))

            lidar_slice = lidar_states[i * self._n_rays : (i + 1) * self._n_rays]
            components.append(lidar_slice.reshape(-1))

            obs[i] = np.concatenate(components).astype(np.float32)

        global_obs = np.concatenate([
            agent_states.reshape(-1),
            goal_states.reshape(-1),
            lidar_states.reshape(-1),
        ]).astype(np.float32)
        return obs, global_obs

    def get_global_obs(self) -> Optional[Array]:
        return None if self._last_global_obs is None else self._last_global_obs.copy()


__all__ = ["GCBFMAPPOEnv"]
