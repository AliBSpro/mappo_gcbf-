"""Runner for continuous-action GCBF environments using MAPPO."""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import torch

from onpolicy.runner.shared.base_runner import Runner


def _t2n(x):
    return x.detach().cpu().numpy()


class GCBFRunner(Runner):
    def _build_share_obs(self, obs: np.ndarray, infos: Optional[List[List[Dict]]] = None) -> np.ndarray:
        if not self.use_centralized_V:
            return obs.copy()

        if infos is not None:
            global_obs_list = [info[0].get("global_obs") if len(info) > 0 else None for info in infos]
        else:
            global_obs_list = self.envs.env_method("get_global_obs")

        share_obs = []
        for env_idx, maybe_obs in enumerate(global_obs_list):
            if maybe_obs is None:
                flattened = obs[env_idx].reshape(self.num_agents, -1)
            else:
                global_vector = np.asarray(maybe_obs, dtype=np.float32)
                flattened = np.repeat(global_vector[None, :], self.num_agents, axis=0)
            share_obs.append(flattened)

        return np.stack(share_obs) if share_obs else obs.copy()

    def __init__(self, config):
        super().__init__(config)

    def run(self):
        self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            for step in range(self.episode_length):
                values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect(step)
                obs, rewards, dones, infos = self.envs.step(actions_env)
                data = (obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic)
                self.insert(data)

            self.compute()
            train_infos = self.train()

            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

            if episode % self.log_interval == 0:
                end = time.time()
                fps = int(total_num_steps / (end - start)) if end > start else 0
                msg = ("\nEnv {self.env_name} Algo {self.algorithm_name} Exp {self.experiment_name} "
                       f"updates {episode}/{episodes} steps {total_num_steps}/{self.num_env_steps} FPS {fps}.\n")
                print(msg)

                env_infos: Dict[str, List[float]] = {"safety_cost": []}
                for info_batch in infos:
                    for agent_info in info_batch:
                        env_infos["safety_cost"].append(agent_info.get("safety_cost", 0.0))
                train_infos["average_episode_rewards"] = np.mean(self.buffer.rewards) * self.episode_length
                self.log_train(train_infos, total_num_steps)
                self.log_env(env_infos, total_num_steps)

            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    def warmup(self):
        obs = self.envs.reset()
        share_obs = self._build_share_obs(obs)
        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = obs.copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        value, action, action_log_prob, rnn_states, rnn_states_critic = self.trainer.policy.get_actions(
            np.concatenate(self.buffer.share_obs[step]),
            np.concatenate(self.buffer.obs[step]),
            np.concatenate(self.buffer.rnn_states[step]),
            np.concatenate(self.buffer.rnn_states_critic[step]),
            np.concatenate(self.buffer.masks[step]),
        )

        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))

        actions_env = actions.copy()
        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def insert(self, data):
        obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones == True] = np.zeros(((dones == True).sum(), *self.buffer.rnn_states_critic.shape[3:]), dtype=np.float32)

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

        share_obs = self._build_share_obs(obs, infos)

        self.buffer.insert(share_obs, obs, rnn_states, rnn_states_critic, actions, action_log_probs, values, rewards, masks)

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        eval_obs = self.eval_envs.reset()

        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, *self.buffer.rnn_states.shape[2:]), dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        for _ in range(self.episode_length):
            self.trainer.prep_rollout()
            eval_action, eval_rnn_states = self.trainer.policy.act(
                np.concatenate(eval_obs),
                np.concatenate(eval_rnn_states),
                np.concatenate(eval_masks),
                deterministic=True,
            )
            eval_actions = np.array(np.split(_t2n(eval_action), self.n_eval_rollout_threads))
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))

            eval_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions)
            eval_episode_rewards.append(eval_rewards)

            eval_rnn_states[eval_dones == True] = np.zeros(((eval_dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)

        eval_episode_rewards = np.array(eval_episode_rewards)
        eval_env_infos = {"eval_average_episode_rewards": np.sum(eval_episode_rewards, axis=0)}
        eval_average_episode_rewards = np.mean(eval_env_infos['eval_average_episode_rewards'])
        print(f"eval average episode rewards of agent: {eval_average_episode_rewards}")
        self.log_env(eval_env_infos, total_num_steps)


__all__ = ["GCBFRunner"]
