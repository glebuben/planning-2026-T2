from copy import deepcopy

import torch

from data_generation_custom import collect_expert_data
from eval import evaluate_policy
from task_2 import fit_bc
from train import train_dagger


def fit_dagger(warm_start, states, actions, *, iterations, episodes_per_iter,
               rollout_seeds, seed, epochs=10, gamma=0.0, return_dataset=False):
    """Run one experiment from an independent copy of the same BC checkpoint."""
    return train_dagger(
        deepcopy(warm_start), states, actions, iterations=iterations,
        episodes_per_iter=episodes_per_iter, epochs=epochs, gamma=gamma,
        seed=seed, rollout_seeds=rollout_seeds, device='cpu',
        return_history=True, verbose=False, return_dataset=return_dataset,
    )


def main():
    torch.set_num_threads(1)
    states, actions = collect_expert_data(episodes=5, max_steps=500, seeds=range(5))
    warm_start, _ = fit_bc(states, actions, seed=0, epochs=30)
    model, rounds = fit_dagger(warm_start, states, actions, iterations=3,
                               episodes_per_iter=5, rollout_seeds=range(5, 20), seed=0)
    for result in rounds:
        print(f"Round {result['round']}: {result['labels_added']} new expert labels")
    evaluate_policy(model, episodes=30)


if __name__ == '__main__':
    main()
