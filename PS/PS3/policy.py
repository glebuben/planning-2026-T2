import torch, torch.nn as nn
import numpy as np

def expert_policy(state: np.ndarray) -> int:
    """
    Linear state-feedback controller for CartPole.

    Parameters
    ----------
    state : np.ndarray, shape (4,)
        [cart_position, cart_velocity, pole_angle, pole_velocity]
    Returns
    -------
    action : int
        0 → push left, 1 → push right
    """
    # Local upright model: s_dot = A @ s + B * u (force in newtons).
    # Task 1C constructs A, B from Gymnasium's uniform-rod equations.
    # Q = diag(1, 1, 10, 1), R = [[0.1]];
    # P = scipy.linalg.solve_continuous_are(A, B, Q, R).
    # K_lqr = solve(R, B.T @ P) gives u = -K_lqr @ s.
    # This function uses score = K @ s, hence K below equals -K_lqr.
    # Positive score selects +10 N; otherwise the action applies -10 N.
    # LQR's continuous-model guarantee does not cover this quantization.
    K = np.array([3.162277660168388, 5.915494347388188, 49.50716841885046, 12.844396293375313])
    torque = np.dot(K, state)
    a = 0
    if torque>0:     # >0 → right, else left
        a = 1
    return a


class Net_IL(nn.Module):
    def __init__(self, input_dim=4, out_dim=1, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features = input_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features = hidden_dim, out_features= out_dim)
        )

    def forward(self, x):
        # x shape: (batch, input_dim)
        return self.net(x)