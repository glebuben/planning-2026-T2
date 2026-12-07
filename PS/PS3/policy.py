import numpy as np
import torch.nn as nn


STARTER_GAINS = np.array([-2.0, -2.0, 12.0, 3.0])
CART_GAIN_SCALE = 0.05
EXPERT_GAINS = STARTER_GAINS * np.array([CART_GAIN_SCALE, CART_GAIN_SCALE, 1.0, 1.0])


def feedback_action(state: np.ndarray, gains: np.ndarray) -> int:
    """Quantize the signed linear feedback score to action 0 or 1."""
    return int(np.dot(gains, state) > 0)

def expert_policy(state: np.ndarray) -> int:
    """Linear CartPole feedback using the gains selected in Task 1."""
    return feedback_action(state, EXPERT_GAINS)


class Net_IL(nn.Module):
    def __init__(self, input_dim=4, out_dim=1, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features=input_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=out_dim),
        )

    def forward(self, x):
        # x shape: (batch, input_dim)
        return self.net(x)
