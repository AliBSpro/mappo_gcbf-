import numpy as np

from bridge.envs import GCBFMAPPOEnv


def test_reset_and_step():
    env = GCBFMAPPOEnv(env_id="DoubleIntegrator", num_agents=2, area_size=4.0, n_rays=4, seed=0)
    obs = env.reset()
    assert obs.shape == (2, env.obs_spec.obs_dim)
    action = np.zeros((2, env._jax_env.action_dim), dtype=np.float32)
    next_obs, rewards, dones, infos = env.step(action)
    assert next_obs.shape == obs.shape
    assert rewards.shape == (2,)
    assert dones.shape == (2,)
    assert len(infos) == 2


if __name__ == "__main__":
    test_reset_and_step()
    print("ok")
