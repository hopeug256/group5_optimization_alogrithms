"""Part A: Unconstrained optimization for logistic regression from scratch."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return np.where(
        z_clipped >= 0,
        1.0 / (1.0 + np.exp(-z_clipped)),
        np.exp(z_clipped) / (1.0 + np.exp(z_clipped)),
    )


def logistic_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Binary cross-entropy (logistic) loss."""
    p = np.clip(sigmoid(X @ w), 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def logistic_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gradient of logistic loss: (1/n) X^T (p - y)."""
    n = X.shape[0]
    p = sigmoid(X @ w)
    return (X.T @ (p - y)) / n


def logistic_hessian(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Hessian of logistic loss: (1/n) X^T diag(p * (1 - p)) X."""
    n = X.shape[0]
    p = sigmoid(X @ w)
    weights = p * (1.0 - p)
    return (X.T * weights) @ X / n


def condition_number(H: np.ndarray) -> float:
    """Compute the 2-norm condition number of a matrix."""
    return float(np.linalg.cond(H))


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.01,
    tol: float = 1e-6,
    max_iter: int = 1000,
    w0: np.ndarray = None,
):
    """Vanilla gradient descent from scratch with tolerance and max_iter stopping."""
    w = np.zeros(X.shape[1]) if w0 is None else w0.copy()
    losses = [logistic_loss(X, y, w)]
    diverged = False

    for k in range(1, max_iter + 1):
        grad = logistic_gradient(X, y, w)
        if not np.all(np.isfinite(grad)):
            diverged = True
            break
        w_new = w - lr * grad
        loss_new = logistic_loss(X, y, w_new)
        if not np.isfinite(loss_new) or np.linalg.norm(w_new) > 1e8:
            diverged = True
            break
        losses.append(loss_new)
        if np.linalg.norm(w_new - w) < tol:
            w = w_new
            break
        w = w_new

    return w, losses, diverged


def momentum_gd(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    beta: float = 0.9,
    tol: float = 1e-6,
    max_iter: int = 1000,
    w0: np.ndarray = None,
):
    """Gradient descent with classical momentum."""
    w = np.zeros(X.shape[1]) if w0 is None else w0.copy()
    v = np.zeros_like(w)
    losses = [logistic_loss(X, y, w)]

    for k in range(1, max_iter + 1):
        grad = logistic_gradient(X, y, w)
        v = beta * v + grad
        w_new = w - lr * v
        losses.append(logistic_loss(X, y, w_new))
        if np.linalg.norm(w_new - w) < tol:
            w = w_new
            break
        w = w_new

    return w, losses


def newton_method(
    X: np.ndarray,
    y: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 50,
    ridge: float = 1e-6,
    w0: np.ndarray = None,
):
    """
    Newton's method for logistic regression.
    Solves H(w) * delta = grad(w) via np.linalg.solve (never forms H^{-1} explicitly).
    """
    d = X.shape[1]
    w = np.zeros(d) if w0 is None else w0.copy()
    losses = [logistic_loss(X, y, w)]

    for k in range(1, max_iter + 1):
        grad = logistic_gradient(X, y, w)
        H = logistic_hessian(X, w) + ridge * np.eye(d)
        delta = np.linalg.solve(H, grad)
        w_new = w - delta
        losses.append(logistic_loss(X, y, w_new))
        if np.linalg.norm(delta) < tol:
            w = w_new
            break
        w = w_new

    return w, losses


def run_part_a(X_raw, y, out_dir: str = "."):
    """Run all Part A experiments, print diagnostics, and save plots."""
    from data import standardize_features, add_intercept

    X_raw_int = add_intercept(X_raw)
    X_std, _, _ = standardize_features(X_raw)
    X_std_int = add_intercept(X_std)

    # 1 & 2: Learning rate sensitivity on raw (poorly conditioned) features
    lrs = [0.001, 0.01, 0.1, 1.0]
    lr_results = {}
    plt.figure(figsize=(8, 5))
    for lr in lrs:
        w, losses, diverged = gradient_descent(X_raw_int, y, lr=lr, max_iter=500)
        lr_results[lr] = {
            "final_loss": losses[-1],
            "iters": len(losses) - 1,
            "diverged": diverged,
            "w": w,
        }
        label = f"eta = {lr}" + (" (diverged/capped)" if diverged else "")
        plt.plot(losses[:200], label=label)

    plt.xlabel("Iteration")
    plt.ylabel("Logistic Loss L(w)")
    plt.title("Part A.2: Learning Rate Sensitivity (Raw Ill-Conditioned Data)")
    plt.yscale("log")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/part_a_lr_sensitivity.png", dpi=150)
    plt.close()

    # 3: Condition number diagnosis before vs after standardization
    w_zero_raw = np.zeros(X_raw_int.shape[1])
    w_zero_std = np.zeros(X_std_int.shape[1])
    cond_raw = condition_number(logistic_hessian(X_raw_int, w_zero_raw))
    cond_std = condition_number(logistic_hessian(X_std_int, w_zero_std))

    # 4: Fix slow convergence — compare Vanilla GD (raw & std), Momentum (std), Newton (std)
    _, losses_gd_raw, _ = gradient_descent(X_raw_int, y, lr=0.001, tol=1e-5, max_iter=2000)
    w_gd_std, losses_gd_std, _ = gradient_descent(X_std_int, y, lr=0.1, tol=1e-5, max_iter=2000)
    w_mom_std, losses_mom_std = momentum_gd(X_std_int, y, lr=0.1, beta=0.9, tol=1e-5, max_iter=2000)
    w_newt_std, losses_newt_std = newton_method(X_std_int, y, tol=1e-8, max_iter=50)

    plt.figure(figsize=(8, 5))
    plt.plot(losses_gd_raw, label=f"Vanilla GD (raw, lr=0.001) [{len(losses_gd_raw)-1} iters]")
    plt.plot(losses_gd_std, label=f"Vanilla GD (std, lr=0.1) [{len(losses_gd_std)-1} iters]")
    plt.plot(losses_mom_std, label=f"Momentum (std, lr=0.1, beta=0.9) [{len(losses_mom_std)-1} iters]")
    plt.plot(losses_newt_std, "o-", markersize=4, label=f"Newton's Method (std) [{len(losses_newt_std)-1} iters]")
    plt.xlabel("Iteration")
    plt.ylabel("Logistic Loss L(w)")
    plt.title("Part A.4: Convergence Speed Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/part_a_convergence_comparison.png", dpi=150)
    plt.close()

    return {
        "lr_results": lr_results,
        "cond_raw": cond_raw,
        "cond_std": cond_std,
        "gd_raw_iters": len(losses_gd_raw) - 1,
        "gd_raw_loss": losses_gd_raw[-1],
        "gd_std_iters": len(losses_gd_std) - 1,
        "gd_std_loss": losses_gd_std[-1],
        "mom_std_iters": len(losses_mom_std) - 1,
        "mom_std_loss": losses_mom_std[-1],
        "newt_std_iters": len(losses_newt_std) - 1,
        "newt_std_loss": losses_newt_std[-1],
        "w_unconstrained": w_newt_std,
        "X_std_int": X_std_int,
    }
