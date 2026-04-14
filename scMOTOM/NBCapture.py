import torch
from torch.distributions import NegativeBinomial


class NBCapture:
    """
    Negative Binomial likelihood with per-cell capture efficiency.

    Observed counts are modeled as:
        λ ~ NB(μ, θ)            (true expression)
        x | λ ~ Binomial(λ, c)  (capture process)
    which convolves to:
        x ~ NB(μ·c, θ)

    where θ = μ² / (σ² − μ) is the dispersion derived from the
    predicted mean μ and variance σ² = exp(logvar).
    """

    def __init__(self, mu, logvar, c, eps=1e-8):
        """
        Args:
            mu:     (B, N) positive NB mean of true expression
            logvar: (B, N) log-variance of true expression NB
            c:      (B,)   per-cell capture efficiency in (0, 1]
            eps:    numerical stability constant
        """
        var = torch.exp(logvar)
        theta = mu.square() / (var - mu).clamp(min=eps)       # (B, N)
        mu_obs = mu * c.unsqueeze(-1)                          # (B, N)
        logits = torch.log(mu_obs + eps) - torch.log(theta + eps)

        self.dist = NegativeBinomial(total_count=theta, logits=logits)

    @property
    def mean(self):
        """(B, N) observed mean: μ·c"""
        return self.dist.mean

    @property
    def std(self):
        """(B, N) observed standard deviation"""
        return self.dist.variance.sqrt()

    def sample(self, n_samples=1):
        """
        Args:
            n_samples: number of independent draws
        Returns:
            (n_samples, B, N) count tensor
        """
        return self.dist.sample((n_samples,))

    def log_prob(self, x):
        """
        Args:
            x: (B, N) observed counts
        Returns:
            (B, N) per-element log-probability
        """
        return self.dist.log_prob(x)
