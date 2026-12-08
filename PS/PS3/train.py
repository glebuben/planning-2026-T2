import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from policy import expert_policy


def reset_cartpole(env, *, seed=None, initial_state=None):
    """Use a standard random reset, or set one explicit valid CartPole state.

    Preserve float64 internally: rounding an exact angle boundary to float32
    before the first step can move it slightly outside the termination limit.
    The returned observation has the environment's usual float32 dtype.
    """
    obs, info = env.reset(seed=seed)
    if initial_state is not None:
        state = np.array(initial_state, dtype=np.float64, copy=True)
        if state.shape != (4,) or not np.isfinite(state).all():
            raise ValueError('initial_state must contain four finite coordinates')
        plant = env.unwrapped
        if abs(state[0]) > plant.x_threshold or abs(state[2]) > plant.theta_threshold_radians:
            raise ValueError('initial_state is outside CartPole termination limits')
        plant.state = state
        obs = state.astype(np.float32)
    return obs, info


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



def train_bc(policy, states, actions, epochs=30, batch_size=64, lr=1e-3,
             *, device=None, seed=None, return_history=False, verbose=True,
             max_updates=None):
    """Fit binary expert labels; max_updates optionally caps Adam steps.

    The cap supports matched-optimization controls. With no cap, each epoch
    traverses the full dataset. Epoch loss is averaged over samples processed.
    """
    if epochs < 1 or batch_size < 1 or len(states) == 0:
        raise ValueError('Training requires samples, positive epochs and a positive batch size.')
    if max_updates is not None and (not isinstance(max_updates, int) or max_updates < 1):
        raise ValueError('max_updates must be a positive integer or None')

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
    updates = 0
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        seen = 0
        for batch_states, batch_labels in loader:
            batch_states = batch_states.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            logits = policy(batch_states)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_states)
            seen += len(batch_states)
            updates += 1
            if max_updates is not None and updates >= max_updates:
                break
        history.append(epoch_loss / seen)
        if verbose:
            print(f'Epoch {epoch:02d} - loss: {history[-1]:.4f}')
        if max_updates is not None and updates >= max_updates:
            break

    return (policy, history) if return_history else policy


def _collect_dagger_round(env, model, reset_seeds, max_steps, gamma, rng):
    act = policy_action(model)
    states, expert_actions, lengths = [], [], []
    interventions = 0
    for seed in reset_seeds:
        obs, _ = env.reset(seed=seed)
        for step in range(1, max_steps + 1):
            expert_action = expert_policy(obs)
            states.append(obs)
            expert_actions.append(expert_action)
            if gamma and rng.random() < gamma:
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
                 lr=1e-3, *, gamma=0.0, device=None, seed=None, rollout_seeds=None,
                 return_history=False, verbose=True, return_dataset=False):
    """Warm-start BC and aggregate expert labels under the current policy.

    gamma is the probability of executing the expert action during collection.
    If return_dataset is true, return (model, history, (states, actions)); this
    exposes the final fixed data for controls without collecting new rollouts.
    """
    if iterations < 1 or episodes_per_iter < 1 or max_steps < 1:
        raise ValueError('DAgger needs positive iterations, episodes per round and rollout length.')
    if not 0 <= gamma <= 1:
        raise ValueError('gamma must be an expert-action probability in [0, 1].')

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
                env, model, batch_seeds, max_steps, gamma, mixture_rng,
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

    if return_dataset:
        return model, history, (states, actions)
    return (model, history) if return_history else model
