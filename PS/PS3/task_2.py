from pathlib import Path

import torch

from data_generation_custom import collect_expert_data
from eval import evaluate_policy
from policy import Net_IL
from train import train_bc
from visualize_custom import record_policy_episode


def new_policy(seed):
    """Initialize the supplied Net_IL architecture reproducibly on CPU."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Net_IL(input_dim=4, out_dim=1)


def fit_bc(states, actions, *, seed, epochs):
    """Train a fresh CPU model and return its epoch losses."""
    return train_bc(new_policy(seed), states, actions, epochs=epochs, device='cpu',
                    seed=seed, return_history=True, verbose=False)


def main():
    torch.set_num_threads(1)
    print('Initialized policy')
    evaluate_policy(new_policy(0), episodes=30)
    states, actions = collect_expert_data(episodes=5, max_steps=500, seeds=range(5))
    model, losses = fit_bc(states, actions, seed=0, epochs=30)
    print(f'Collected {len(states)} pairs. Loss: {losses[0]:.4f} to {losses[-1]:.4f}')
    evaluate_policy(model, episodes=30)
    outputs = Path('outputs')
    outputs.mkdir(exist_ok=True)
    torch.save(model.state_dict(), outputs / 'bc_model.pth')
    record_policy_episode(model, video_folder=outputs, seed=10_000, fps=25,
                          name_prefix='bc', file_format='gif')


if __name__ == '__main__':
    main()
