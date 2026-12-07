from pathlib import Path

import numpy as np
import torch

from data_generation import collect_expert_data
from eval import evaluate_policy
from policy import Net_IL
from train import train_bc
from visualize import record_policy_episode


def random_policy(seed):
    """Draw independent left/right actions with probability 1/2."""
    rng = np.random.default_rng(seed)

    def act(_obs):
        return int(rng.integers(2))

    return act


def new_policy(seed):
    """Initialize the supplied architecture reproducibly on CPU."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Net_IL(input_dim=4, out_dim=1)


def fit_bc(states, actions, *, seed, epochs):
    """Train a fresh CPU model and return its epoch losses."""
    return train_bc(new_policy(seed), states, actions, epochs=epochs, device='cpu',
                    seed=seed, return_history=True, verbose=False)


def main():
    torch.set_num_threads(1)
    eval_seeds = range(10_000, 10_030)
    for label, actor in [('Uniform random', random_policy(0)), ('Untrained network', new_policy(0))]:
        print(label)
        evaluate_policy(actor, seeds=eval_seeds)
    states, actions = collect_expert_data(episodes=5, max_steps=500, seeds=range(5))
    model, losses = fit_bc(states, actions, seed=0, epochs=30)
    print(f'Collected {len(states)} pairs. Loss: {losses[0]:.4f} to {losses[-1]:.4f}')
    evaluate_policy(model, seeds=eval_seeds)
    outputs = Path('outputs')
    outputs.mkdir(exist_ok=True)
    torch.save(model.state_dict(), outputs / 'bc_model.pth')
    record_policy_episode(model, video_folder=outputs, seed=10_000, fps=25,
                          name_prefix='bc', file_format='gif')


if __name__ == '__main__':
    main()
