#!/usr/bin/env python
"""Training entry for GCBF+ tasks with MAPPO."""
import argparse
import os
import socket
from pathlib import Path

# 设置环境变量避免JAX多进程冲突
os.environ['JAX_PLATFORM_NAME'] = 'cpu'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
if 'WANDB_MODE' not in os.environ:
    os.environ['WANDB_MODE'] = 'disabled'

import numpy as np
import setproctitle
import torch
import wandb
import yaml

from onpolicy.config import get_config
from onpolicy.envs.env_wrappers import SubprocVecEnv, DummyVecEnv

from bridge.envs import GCBFMAPPOEnv
from bridge.runner.gcbf_runner import GCBFRunner


def make_env(all_args):
    def get_env_fn(rank):
        def init_env():
            env = GCBFMAPPOEnv(
                env_id=all_args.gcbf_env,
                num_agents=all_args.num_agents,
                area_size=all_args.area_size,
                max_travel=all_args.max_travel,
                n_rays=all_args.n_rays,
                seed=all_args.seed + rank * 9973,
            )
            env.seed(all_args.seed + rank * 9973)
            return env
        return init_env

    # 强制使用DummyVecEnv避免多进程冲突
    return DummyVecEnv([get_env_fn(0)])


def load_yaml_defaults(parser: argparse.ArgumentParser, config_path: str):
    if not config_path:
        return
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not data:
        return
    ppo_yaml = data.get("ppo", {})
    fusion_yaml = data.get("fusion", {})

    parser.set_defaults(
        num_agents=data.get("num_agents"),
        area_size=data.get("area_size", 4.0),
        gcbf_env=data.get("reference_env", "DoubleIntegrator"),
        n_rays=data.get("ppo", {}).get("n_rays", 32),
        n_rollout_threads=1,  # 强制单线程避免多进程问题
        episode_length=ppo_yaml.get("episode_length", 32),
        num_env_steps=int(ppo_yaml.get("num_env_steps", 5e6)),
        lr=ppo_yaml.get("lr", 3e-4),
        ppo_epoch=ppo_yaml.get("ppo_epoch", 10),
        num_mini_batch=ppo_yaml.get("num_mini_batch", 4),
        clip_param=ppo_yaml.get("clip_param", 0.2),
        entropy_coef=ppo_yaml.get("entropy_coef", 0.01),
        value_loss_coef=ppo_yaml.get("value_loss_coef", 0.5),
        hidden_size=ppo_yaml.get("hidden_size", 128),
        layer_N=ppo_yaml.get("layer_N", 2),
        use_ReLU=ppo_yaml.get("use_ReLU", True),
        use_feature_normalization=ppo_yaml.get("use_feature_normalization", True),
        loss_action_coef=fusion_yaml.get("loss_action_coef", 1e-4),
        horizon=fusion_yaml.get("horizon", 32),
        alpha=fusion_yaml.get("alpha", 1.0),
    )


def parse_args(args, parser):
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--gcbf-env", type=str, default="DoubleIntegrator")
    parser.add_argument("--area-size", type=float, default=4.0)
    parser.add_argument("--max-travel", type=float, default=None)
    parser.add_argument("--n-rays", type=int, default=32)
    parser.add_argument("--use-eval", action="store_true", default=False)

    known_args, _ = parser.parse_known_args(args)
    load_yaml_defaults(parser, known_args.config)
    all_args = parser.parse_known_args(args)[0]
    return all_args


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)

    all_args.env_name = "gcbf"
    all_args.n_rollout_threads = 1  # 强制单线程
    if all_args.algorithm_name == "rmappo":
        all_args.use_recurrent_policy = True
        all_args.use_naive_recurrent_policy = False
    else:
        all_args.use_recurrent_policy = False
        all_args.use_naive_recurrent_policy = False

    if all_args.cuda and torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    run_dir = Path("results") / all_args.env_name / all_args.gcbf_env / all_args.algorithm_name / all_args.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 确保wandb正确配置
    if all_args.use_wandb and os.environ.get('WANDB_MODE') != 'disabled':
        try:
            run = wandb.init(
                config=all_args,
                project="gcbf-mappo",
                entity=all_args.user_name,
                notes=socket.gethostname(),
                name=f"{all_args.algorithm_name}_{all_args.experiment_name}_seed{all_args.seed}",
                group=all_args.gcbf_env,
                dir=str(run_dir),
                job_type="training",
                reinit=True,
            )
        except Exception as e:
            print(f"Warning: wandb initialization failed: {e}")
            all_args.use_wandb = False
    else:
        all_args.use_wandb = False
        existing = [d for d in run_dir.glob("run*") if d.is_dir()]
        idx = max([int(d.name.replace("run", "")) for d in existing], default=0) + 1
        run_dir = run_dir / f"run{idx}"
        run_dir.mkdir(parents=True, exist_ok=True)

    setproctitle.setproctitle(
        f"{all_args.algorithm_name}-{all_args.env_name}-{all_args.experiment_name}@{all_args.user_name}"
    )

    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)

    print(f"Starting training with config:")
    print(f"- Environment: {all_args.gcbf_env}")
    print(f"- Agents: {all_args.num_agents}")
    print(f"- Episode length: {all_args.episode_length}")
    print(f"- Total steps: {all_args.num_env_steps}")
    print(f"- Use wandb: {all_args.use_wandb}")
    print(f"- Rollout threads: {all_args.n_rollout_threads}")

    envs = make_env(all_args)
    eval_envs = make_env(all_args) if all_args.use_eval else None
    num_agents = all_args.num_agents

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir,
    }

    runner = GCBFRunner(config)
    runner.run()

    envs.close()
    if eval_envs is not None and eval_envs is not envs:
        eval_envs.close()

    if all_args.use_wandb:
        run.finish()
    else:
        runner.writter.export_scalars_to_json(str(Path(runner.log_dir) / "summary.json"))
        runner.writter.close()


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
