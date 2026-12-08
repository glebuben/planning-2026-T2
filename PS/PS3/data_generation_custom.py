"""Collect expert demonstrations with controlled per-episode reset seeds.

The supplied collector does not expose seeds. This interface makes training
datasets repeatable and gives different dataset sizes a common episode prefix,
so changing a training setting need not also change the random demonstrations.
It uses the same expert, physics and default reset distribution. Equivalent
control with the supplied collector would require storing and reusing data.
"""

import gymnasium as gym
import numpy as np
from tqdm import tqdm

from policy import expert_policy


def collect_expert_data(env_name='CartPole-v1', episodes=100, max_steps=200,
                        *, seeds=None, verbose=True):
    """Collect one expert action for each pre-action observation."""
    reset_seeds = [None] * episodes if seeds is None else list(seeds)
    if episodes < 1 or max_steps < 1 or len(reset_seeds) != episodes:
        raise ValueError('Provide a positive rollout budget and one seed per episode.')

    states, actions = [], []
    with gym.make(env_name) as env:
        for seed in tqdm(reset_seeds, desc='Collecting demos', disable=not verbose):
            obs, _ = env.reset(seed=seed)
            for _ in range(max_steps):
                action = expert_policy(obs)
                states.append(obs)
                actions.append(action)
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break

    return np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.int64)
