"""Loss functions for EVGRU (v2 demand-space formulation)."""
import torch


def demand_space_loss(x_hat, x_obs, theta_hat, gamma_t, lam, theta_0, reduction="mean"):
    """L = L_fc + lam * L_reg in demand space."""
    d_hat = x_hat * theta_hat * gamma_t
    d_obs = x_obs * theta_0   * gamma_t
    fc = (d_hat - d_obs).abs()
    fc_loss = fc.mean() if reduction == "mean" else fc.sum()
    reg_loss = ((theta_hat - theta_0) ** 2).mean()
    return fc_loss + lam * reg_loss


def parameterise_theta(z):
    """theta_hat = sigmoid(z) enforces theta_hat in (0, 1)."""
    return torch.sigmoid(z)
