"""JAX-side utilities for loading and executing exported MAPPO policies."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
import yaml


@dataclass(frozen=True)
class LinearLayer:
    weight: jnp.ndarray  # shape: (out_dim, in_dim)
    bias: jnp.ndarray    # shape: (out_dim,)


@dataclass(frozen=True)
class Block:
    linear: LinearLayer
    ln_weight: jnp.ndarray
    ln_bias: jnp.ndarray


@dataclass(frozen=True)
class PolicyParams:
    feature_norm: Optional[Block]
    fc1: Block
    fc2: Tuple[Block, ...]
    act_mean: LinearLayer
    act_logstd: jnp.ndarray
    activation: str
    ln_eps: float

    @property
    def action_dim(self) -> int:
        return int(self.act_mean.weight.shape[0])


@dataclass
class PolicyBundle:
    params: PolicyParams

    def __post_init__(self) -> None:
        self._activation = _get_activation(self.params.activation)

    def _layer_norm(self, x: jnp.ndarray, weight: jnp.ndarray, bias: jnp.ndarray) -> jnp.ndarray:
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.var(x, axis=-1, keepdims=True)
        normed = (x - mean) / jnp.sqrt(var + self.params.ln_eps)
        return normed * weight + bias

    def _linear(self, linear: LinearLayer, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.dot(x, linear.weight.T) + linear.bias

    def _block(self, block: Block, x: jnp.ndarray) -> jnp.ndarray:
        x = self._linear(block.linear, x)
        x = self._activation(x)
        return self._layer_norm(x, block.ln_weight, block.ln_bias)

    def apply(self, obs: Union[np.ndarray, jnp.ndarray], *, deterministic: bool = True,
              rng: Optional[jax.Array] = None) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Run the policy forward.

        Returns a tuple (actions, log_std).
        """
        x = jnp.asarray(obs, dtype=jnp.float32)

        if self.params.feature_norm is not None:
            fn = self.params.feature_norm
            x = self._layer_norm(x, fn.ln_weight, fn.ln_bias)
        x = self._block(self.params.fc1, x)
        for block in self.params.fc2:
            x = self._block(block, x)

        mean = self._linear(self.params.act_mean, x)
        log_std = self.params.act_logstd

        if deterministic or rng is None:
            return mean, log_std

        noise = jax.random.normal(rng, mean.shape, dtype=mean.dtype)
        return mean + jnp.exp(log_std) * noise, log_std


def _split_blocks(weights: Dict[str, np.ndarray]) -> Tuple[Block, Tuple[Block, ...]]:
    fc1 = Block(
        linear=LinearLayer(jnp.asarray(weights["mlp.fc1.weight"]), jnp.asarray(weights["mlp.fc1.bias"])),
        ln_weight=jnp.asarray(weights["mlp.fc1.ln_weight"]),
        ln_bias=jnp.asarray(weights["mlp.fc1.ln_bias"]),
    )

    fc2_blocks = []
    idx = 0
    while f"mlp.fc2.{idx}.weight" in weights:
        block = Block(
            linear=LinearLayer(jnp.asarray(weights[f"mlp.fc2.{idx}.weight"]), jnp.asarray(weights[f"mlp.fc2.{idx}.bias"])),
            ln_weight=jnp.asarray(weights[f"mlp.fc2.{idx}.ln_weight"]),
            ln_bias=jnp.asarray(weights[f"mlp.fc2.{idx}.ln_bias"]),
        )
        fc2_blocks.append(block)
        idx += 1
    return fc1, tuple(fc2_blocks)


def _get_activation(name: str):
    if name == "relu":
        return jax.nn.relu
    if name == "tanh":
        return jnp.tanh
    raise ValueError(f"Unsupported activation '{name}'")


def load_policy(weights_path: Path, meta_path: Path) -> PolicyBundle:
    weights_raw = np.load(weights_path)
    weights = {k: weights_raw[k] for k in weights_raw.files}

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f)

    fc1, fc2 = _split_blocks(weights)
    feature_norm = None
    if "mlp.feature_norm.weight" in weights:
        feature_norm = Block(
            linear=LinearLayer(jnp.eye(weights["mlp.fc1.weight"].shape[1]), jnp.zeros(weights["mlp.fc1.weight"].shape[1])),
            ln_weight=jnp.asarray(weights["mlp.feature_norm.weight"]),
            ln_bias=jnp.asarray(weights["mlp.feature_norm.bias"]),
        )

    params = PolicyParams(
        feature_norm=feature_norm,
        fc1=fc1,
        fc2=fc2,
        act_mean=LinearLayer(jnp.asarray(weights["act.fc_mean.weight"]), jnp.asarray(weights["act.fc_mean.bias"])),
        act_logstd=jnp.asarray(weights["act.logstd"]),
        activation=meta.get("activation", "relu"),
        ln_eps=float(meta.get("layer_norm_eps", 1e-5)),
    )

    return PolicyBundle(params=params)

