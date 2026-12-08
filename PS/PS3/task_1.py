import gymnasium as gym
import numpy as np

from train import reset_cartpole
from policy import expert_policy
from visualize_custom import record_expert_episode


def cartpole_spaces():
    """Return the benchmark's spaces and episode horizon."""
    with gym.make('CartPole-v1') as env:
        return env.observation_space, env.action_space, env.spec.max_episode_steps


def expert_trajectory(seed, *, initial_state=None):
    """Return observations (including the final state) and executed actions.

    An explicit initial_state overrides the standard random reset.
    """
    states, actions = [], []
    with gym.make('CartPole-v1') as env:
        obs, _ = reset_cartpole(env, seed=seed, initial_state=initial_state)
        states.append(obs)
        for _ in range(env.spec.max_episode_steps):
            action = expert_policy(obs)
            actions.append(action)
            obs, _, terminated, truncated, _ = env.step(action)
            states.append(obs)
            if terminated or truncated:
                break
    return np.asarray(states), np.asarray(actions)


def main():
    observations, actions, horizon = cartpole_spaces()
    print(f'Observations: {observations}\nActions: {actions}\nHorizon: {horizon}')
    print('Mean expert episode length:', np.mean([len(expert_trajectory(seed)[1]) for seed in range(30)]))
    record_expert_episode(seed=0, fps=25, name_prefix='expert', file_format='gif')


if __name__ == '__main__':
    main()
