import gymnasium as gym
import numpy as np
import torch


def policy_action(policy):
    """Adapt a binary-logit network or an observation-to-action callable."""
    if not isinstance(policy, torch.nn.Module):
        return policy

    policy.eval()
    parameter = next(policy.parameters())

    @torch.inference_mode()
    def act(obs):
        state = torch.as_tensor(obs, dtype=parameter.dtype, device=parameter.device)
        return int(policy(state.unsqueeze(0)).item() > 0)

    return act


def evaluate_policy(policy, env_name='CartPole-v1', episodes=30, max_steps=500,
                    *, seeds=None, return_lengths=False, verbose=True):
    """Return mean survival length, or the individual episode lengths."""
    reset_seeds = [None] * episodes if seeds is None else list(seeds)
    if episodes < 1 or max_steps < 1 or len(reset_seeds) != episodes:
        raise ValueError('Provide a positive evaluation budget and one seed per episode.')

    act = policy_action(policy)
    lengths = []
    with gym.make(env_name) as env:
        for seed in reset_seeds:
            obs, _ = env.reset(seed=seed)
            for step in range(1, max_steps + 1):
                obs, _, terminated, truncated, _ = env.step(act(obs))
                if terminated or truncated:
                    break
            lengths.append(step)

    lengths = np.asarray(lengths, dtype=np.int64)
    mean_length = float(lengths.mean())
    if verbose:
        print(f'Avg episode length over {episodes} runs: {mean_length:.1f}')
    return lengths if return_lengths else mean_length
