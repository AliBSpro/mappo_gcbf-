#!/usr/bin/env python3
"""Utilities for exporting MAPPO actor checkpoints into JAX-friendly bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import yaml
from gym import spaces

from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float32)


def _collect_fc_layers(state: Dict[str, torch.Tensor]) -> Iterable[Tuple[int, Dict[str, np.ndarray]]]:
    idx = 0
    while f"base.mlp.fc2.{idx}.0.weight" in state:
        yield idx, {
            "weight": _to_numpy(state[f"base.mlp.fc2.{idx}.0.weight"]),
            "bias": _to_numpy(state[f"base.mlp.fc2.{idx}.0.bias"]),
            "ln_weight": _to_numpy(state[f"base.mlp.fc2.{idx}.2.weight"]),
            "ln_bias": _to_numpy(state[f"base.mlp.fc2.{idx}.2.bias"]),
        }
        idx += 1


def _build_actor(state: Dict[str, torch.Tensor], obs_dim: int, action_dim: int, hidden_size: int,
                 layer_n: int, activation: str, use_feature_norm: bool) -> R_Actor:
    args = SimpleNamespace(
        hidden_size=hidden_size,
        gain=0.01,
        use_orthogonal=True,
        use_policy_active_masks=False,
        use_naive_recurrent_policy=False,
        use_recurrent_policy=False,
        recurrent_N=1,
        algorithm_name="mappo",
        use_ReLU=activation == "relu",
        use_feature_normalization=use_feature_norm,
        layer_N=layer_n,
        stacked_frames=1,
    )
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
    action_space = spaces.Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32)
    actor = R_Actor(args, obs_space, action_space)
    actor.load_state_dict(state)
    actor.eval()
    return actor


def export(actor_path: Path, output_dir: Path, activation: str, obs_path: Optional[Path],
           obs_key: str, sample_count: Optional[int]) -> None:
    state: Dict[str, torch.Tensor] = torch.load(actor_path, map_location="cpu")

    hidden_size, obs_dim = state["base.mlp.fc1.0.weight"].shape
    action_dim = state["act.action_out.fc_mean.weight"].shape[0]
    layer_n = sum(1 for _ in _collect_fc_layers(state))
    use_feature_norm = "base.feature_norm.weight" in state

    payload: Dict[str, np.ndarray] = {
        "mlp.fc1.weight": _to_numpy(state["base.mlp.fc1.0.weight"]),
        "mlp.fc1.bias": _to_numpy(state["base.mlp.fc1.0.bias"]),
        "mlp.fc1.ln_weight": _to_numpy(state["base.mlp.fc1.2.weight"]),
        "mlp.fc1.ln_bias": _to_numpy(state["base.mlp.fc1.2.bias"]),
        "act.fc_mean.weight": _to_numpy(state["act.action_out.fc_mean.weight"]),
        "act.fc_mean.bias": _to_numpy(state["act.action_out.fc_mean.bias"]),
        "act.logstd": _to_numpy(state["act.action_out.logstd._bias"].squeeze()),
    }

    if use_feature_norm:
        payload["mlp.feature_norm.weight"] = _to_numpy(state["base.feature_norm.weight"])
        payload["mlp.feature_norm.bias"] = _to_numpy(state["base.feature_norm.bias"])

    for idx, layer_data in _collect_fc_layers(state):
        for name, array in layer_data.items():
            payload[f"mlp.fc2.{idx}.{name}"] = array

    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "policy_weights.npz"
    np.savez(weights_path, **payload)

    meta = {
        "format": "mappo_to_jax/1",
        "activation": activation,
        "use_feature_norm": use_feature_norm,
        "layer_norm_eps": 1e-5,
        "hidden_size": int(hidden_size),
        "layer_n": int(layer_n),
        "obs_dim": int(obs_dim),
        "action_dim": int(action_dim),
        "source_checkpoint": str(actor_path),
    }

    with open(output_dir / "policy_meta.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=True)

    if obs_path is None and sample_count is None:
        return

    if obs_path is not None:
        data = np.load(obs_path)
        if isinstance(data, np.lib.npyio.NpzFile):
            if obs_key not in data:
                raise KeyError(f"Key '{obs_key}' not found in {obs_path}.")
            obs = data[obs_key]
        else:
            obs = data
    else:
        if sample_count is None:
            raise ValueError("sample-count must be provided when obs-path is omitted.")
        rng = np.random.default_rng(seed=0)
        obs = rng.standard_normal(size=(sample_count, obs_dim)).astype(np.float32)

    obs = np.asarray(obs, dtype=np.float32)
    actor = _build_actor(state, obs_dim, action_dim, hidden_size, layer_n, activation, use_feature_norm)
    with torch.no_grad():
        obs_tensor = torch.from_numpy(obs)
        rnn_states = torch.zeros(obs.shape[0], 1, hidden_size)
        masks = torch.ones(obs.shape[0], 1)
        actions, _, _ = actor(obs_tensor, rnn_states, masks, deterministic=True)
        torch_actions = actions.cpu().numpy().astype(np.float32)

    parity_path = output_dir / "parity_samples.npz"
    np.savez(parity_path, obs=obs, torch_actions=torch_actions)

    summary = {
        "exported_weights": str(weights_path),
        "meta": meta,
        "parity_samples": str(parity_path) if obs.size else None,
        "num_observations": int(obs.shape[0]),
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MAPPO actor checkpoint for JAX consumption.")
    parser.add_argument("--actor-path", type=Path, required=True, help="Path to actor.pt checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("bridge/artifacts"), help="Directory to place exported bundle")
    parser.add_argument("--activation", choices=["relu", "tanh"], default="relu", help="Activation assumed by the actor MLP")
    parser.add_argument("--obs-path", type=Path, default=None, help="Optional .npy/.npz file that stores observations for parity check")
    parser.add_argument("--obs-key", type=str, default="obs", help="Key to load from the provided npz file")
    parser.add_argument("--sample-count", type=int, default=None, help="Generate random observations when obs-path is not supplied")
    args = parser.parse_args()

    export(args.actor_path, args.output_dir, args.activation, args.obs_path, args.obs_key, args.sample_count)


if __name__ == "__main__":
    main()

