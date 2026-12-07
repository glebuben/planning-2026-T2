import gymnasium as gym
import numpy as np

from eval import evaluate_policy
from policy import expert_policy
from visualize import record_expert_episode


def cartpole_spaces():
    """Return the benchmark's spaces and episode horizon."""
    with gym.make('CartPole-v1') as env:
        return env.observation_space, env.action_space, env.spec.max_episode_steps


def expert_trajectory(seed):
    """Return observations (including the final state) and executed actions."""
    states, actions = [], []
    with gym.make('CartPole-v1') as env:
        obs, _ = env.reset(seed=seed)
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
    evaluate_policy(expert_policy, seeds=range(30))
    record_expert_episode(seed=0, fps=25, name_prefix='expert', file_format='gif')


if __name__ == '__main__':
    main()
