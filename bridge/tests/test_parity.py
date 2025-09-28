"""Parity test between exported MAPPO policy (NumPy bundle) and JAX implementation."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import jax.numpy as jnp
import numpy as np

from bridge.jax_policy import load_policy


def evaluate(weights: Path, meta: Path, samples: Path, atol: float, rtol: float) -> Tuple[float, float]:
    bundle = load_policy(weights, meta)
    data = np.load(samples)
    obs = data["obs"].astype(np.float32)
    torch_actions = data["torch_actions"].astype(np.float32)

    jax_actions, _ = bundle.apply(obs, deterministic=True)
    diff = np.asarray(jax_actions) - torch_actions
    max_abs = float(np.max(np.abs(diff)))
    mean_abs = float(np.mean(np.abs(diff)))
    if not np.allclose(jax_actions, torch_actions, atol=atol, rtol=rtol):
        raise AssertionError(
            f"Parity check failed: max_abs={max_abs:.3e}, mean_abs={mean_abs:.3e}, "
            f"allowed atol={atol}, rtol={rtol}"
        )
    return max_abs, mean_abs


def main() -> None:
    parser = argparse.ArgumentParser(description="Check PyTorch vs JAX policy parity.")
    parser.add_argument("--bundle-dir", type=Path, default=Path("bridge/artifacts"), help="Directory with exported bundle")
    parser.add_argument("--weights", type=Path, default=None, help="Optional explicit policy_weights.npz path")
    parser.add_argument("--meta", type=Path, default=None, help="Optional explicit policy_meta.yaml path")
    parser.add_argument("--samples", type=Path, default=None, help="Optional explicit parity_samples.npz path")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-6)
    args = parser.parse_args()

    base = args.bundle_dir
    weights = args.weights or base / "policy_weights.npz"
    meta = args.meta or base / "policy_meta.yaml"
    samples = args.samples or base / "parity_samples.npz"

    if not weights.exists() or not meta.exists() or not samples.exists():
        raise FileNotFoundError("Bundle is incomplete. Expected weights, meta, and parity sample files.")

    max_abs, mean_abs = evaluate(weights, meta, samples, args.atol, args.rtol)
    print(f"Parity OK | max_abs={max_abs:.3e}, mean_abs={mean_abs:.3e}")


if __name__ == "__main__":
    main()
