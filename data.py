"""Synthetic fraud dataset generator with class imbalance, poor conditioning, and protected attribute."""

import numpy as np


def generate_fraud_dataset(n_samples: int = 1000, n_features: int = 10, seed: int = 42):
    """
    Generate a synthetic binary fraud dataset (1000 samples, 10 features) with:
    - Class imbalance (~8-10% fraudulent transactions, y = 1)
    - Poor conditioning (features spanning several orders of magnitude + collinearity)
    - A binary protected-group attribute (g in {0, 1}) with higher baseline risk score
      for negative examples so unconstrained models exhibit an FPR disparity > 5%.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    protected : ndarray of shape (n_samples,), binary {0, 1}
    """
    rng = np.random.default_rng(seed)

    # Standard normal latent features
    Z = rng.normal(0.0, 1.0, size=(n_samples, n_features))

    # Introduce collinearity between feature 1 and feature 0
    Z[:, 1] = 0.92 * Z[:, 0] + 0.39 * Z[:, 1]

    # Protected group (~30% of samples)
    protected = (rng.random(n_samples) < 0.30).astype(int)

    # True weights in latent space (sparse-ish signal)
    true_w = np.array([1.2, 0.8, 1.5, -1.0, 0.7, 0.4, -0.5, 0.3, -0.2, 0.1])
    logits = Z @ true_w - 3.8  # negative intercept produces ~10% fraud rate
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n_samples) < probs).astype(float)

    # Inject proxy/measurement bias for protected group after label generation
    # so unconstrained logistic regression exhibits a clear FPR disparity (> 15%)
    Z[protected == 1, 2] += 2.2

    # Apply vastly different feature scales to make the raw Hessian ill-conditioned
    scales = np.array([0.05, 0.1, 1.0, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0])
    X = Z * scales

    return X, y, protected


def standardize_features(X: np.ndarray):
    """Standardize each feature to zero mean and unit variance."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return (X - mean) / std, mean, std


def add_intercept(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones to X for the bias/intercept term."""
    return np.hstack([np.ones((X.shape[0], 1)), X])
