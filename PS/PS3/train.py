import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from eval import policy_action
from policy import expert_policy


def train_bc(policy, states, actions, epochs=30, batch_size=64, lr=1e-3,
             *, device=None, seed=None, return_history=False, verbose=True):
    """Fit the policy in place to binary expert labels using mini-batch Adam."""
    if epochs < 1 or batch_size < 1 or len(states) == 0:
        raise ValueError('Training requires samples, positive epochs and a positive batch size.')

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    policy = policy.to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    observations = torch.as_tensor(states, dtype=torch.float32)
    labels = torch.as_tensor(actions, dtype=torch.float32).reshape(-1, 1)
    dataset = TensorDataset(observations, labels)
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

    policy.train()
    history = []
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for batch_states, batch_labels in loader:
            batch_states = batch_states.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            logits = policy(batch_states)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_states)
        history.append(epoch_loss / len(dataset))
        if verbose:
            print(f'Epoch {epoch:02d} - loss: {history[-1]:.4f}')

    return (policy, history) if return_history else policy


def _collect_dagger_round(env, model, reset_seeds, max_steps, beta, rng):
    act = policy_action(model)
    states, expert_actions, lengths = [], [], []
    interventions = 0
    for seed in reset_seeds:
        obs, _ = env.reset(seed=seed)
        for step in range(1, max_steps + 1):
            expert_action = expert_policy(obs)
            states.append(obs)
            expert_actions.append(expert_action)
            if beta and rng.random() < beta:
                action = expert_action
                interventions += 1
            else:
                action = act(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        lengths.append(step)
    return (np.asarray(states, dtype=np.float32), np.asarray(expert_actions, dtype=np.int64),
            tuple(lengths), interventions)


def train_dagger(model, states, actions, env_name='CartPole-v1', iterations=2,
                 episodes_per_iter=2, max_steps=500, batch_size=64, epochs=30,
                 lr=1e-3, *, beta=0.0, device=None, seed=None, rollout_seeds=None,
                 return_history=False, verbose=True):
    """Warm-start from a BC model and fit on all expert-labeled observations so far."""
    if iterations < 1 or episodes_per_iter < 1 or max_steps < 1:
        raise ValueError('DAgger needs positive iterations, episodes per round and rollout length.')
    if not 0 <= beta <= 1:
        raise ValueError('beta must be an expert-action probability in [0, 1].')

    seed_rng = np.random.default_rng(seed)
    mixture_rng = np.random.default_rng(seed_rng.integers(2**32).item())
    total_episodes = iterations * episodes_per_iter
    reset_seeds = (seed_rng.integers(2**32, size=total_episodes).tolist()
                   if rollout_seeds is None else list(rollout_seeds))
    if len(reset_seeds) != total_episodes:
        raise ValueError('Supply one reset seed for each DAgger episode.')

    history = []
    with gym.make(env_name) as env:
        for iteration in range(1, iterations + 1):
            first = (iteration - 1) * episodes_per_iter
            batch_seeds = reset_seeds[first:first + episodes_per_iter]
            new_states, expert_actions, lengths, interventions = _collect_dagger_round(
                env, model, batch_seeds, max_steps, beta, mixture_rng,
            )
            states = np.concatenate((states, new_states))
            actions = np.concatenate((actions, expert_actions))
            model, losses = train_bc(
                model, states, actions, epochs=epochs, batch_size=batch_size, lr=lr,
                device=device, seed=seed_rng.integers(2**32).item(),
                return_history=True, verbose=False,
            )
            history.append({
                'round': iteration, 'rollout_lengths': lengths, 'interventions': interventions,
                'labels_added': len(new_states), 'dataset_size': len(states), 'losses': losses,
            })
            if verbose:
                print(f'Round {iteration:02d} - {len(new_states)} new labels, '
                      f'{len(states)} total, final loss {losses[-1]:.4f}')

    return (model, history) if return_history else model
