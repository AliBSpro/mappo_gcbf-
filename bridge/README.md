# Bridge Toolkit

Utilities that convert MAPPO PyTorch policies into a JAX representation consumable by GCBF+.

## Export workflow

```powershell
# Activate PyTorch environment first
envs\mappo\Scripts\Activate.ps1
python bridge/export_mappo_policy.py --actor-path results\mappo\di_n8\actor.pt --output-dir bridge\artifacts\di_n8 --sample-count 256
```

Outputs inside the chosen directory:

- `policy_weights.npz`: raw tensors in NumPy format.
- `policy_meta.yaml`: metadata (activation, dims, etc.).
- `parity_samples.npz`: optional verification batch.

Use `--obs-path <samples.npz>` to feed your own observation buffer instead of random samples.

## JAX verification

```powershell
# Activate JAX environment
envs\gcbfplus\Scripts\Activate.ps1
python bridge/tests/test_parity.py --bundle-dir bridge\artifacts\di_n8
```

If the script prints `Parity OK`, the exported bundle matches the PyTorch actor up to numerical tolerance (`1e-5` by default).

## Loading inside JAX

```python
from pathlib import Path
from bridge.jax_policy import load_policy

bundle = load_policy(Path("bridge/artifacts/di_n8/policy_weights.npz"),
                     Path("bridge/artifacts/di_n8/policy_meta.yaml"))
actions, log_std = bundle.apply(obs_array, deterministic=True)
```

The resulting `actions` can be injected as the reference control `u_ref` for GCBF+.

## MAPPO 训练脚本

我们提供 `experiments/run_train_gcbf.py` 来驱动 MAPPO 训练：

```powershell
# 激活 mappo 环境
envs\mappo\Scripts\Activate.ps1
python experiments\run_train_gcbf.py --config bridge\configs\di_n8.yaml --algorithm-name mappo --experiment-name di_n8_debug --seed 1 --user-name local
```

脚本会自动：
- 读取 YAML 配置覆盖 `num_agents`、episode 长度等超参；
- 通过 `GCBFMAPPOEnv` 构建 GCBF+ 对齐的连续控制任务；
- 使用 `GCBFRunner` 处理连续动作空间并保存模型到 `results/gcbf/...`。

完成训练后，可调用 `bridge/export_mappo_policy.py` 对 `actor.pt` 进行跨框架导出，然后切换到 JAX 环境执行 `bridge/tests/test_parity.py` 验证精度。
