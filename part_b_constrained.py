"""Part B: Constrained optimization (fairness constraint) via Projected Gradient Descent."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from part_a_unconstrained import sigmoid, logistic_loss, logistic_gradient


def compute_fpr(X: np.ndarray, y: np.ndarray, protected: np.ndarray, w: np.ndarray, threshold: float = 0.5):
    """Compute overall FPR, protected-group FPR, and absolute fairness violation."""
    p = sigmoid(X @ w)
    y_pred = (p >= threshold).astype(float)

    neg_mask = y == 0
    prot_neg_mask = (y == 0) & (protected == 1)

    fpr_overall = float(np.mean(y_pred[neg_mask] == 1.0)) if np.any(neg_mask) else 0.0
    fpr_protected = float(np.mean(y_pred[prot_neg_mask] == 1.0)) if np.any(prot_neg_mask) else 0.0
    violation = abs(fpr_protected - fpr_overall)
    return fpr_overall, fpr_protected, violation


def roc_auc_trapezoidal(y: np.ndarray, probs: np.ndarray) -> float:
    """
    Compute Area Under the ROC Curve (AUC) from scratch using the Composite
    Trapezoidal Rule on unequally spaced (FPR, TPR) points (Topic 5, Slide 20).
    """
    thresholds = np.concatenate([[1.0 + 1e-9], np.sort(np.unique(probs))[::-1], [-1e-9]])
    pos = y == 1
    neg = y == 0
    n_pos = np.sum(pos)
    n_neg = np.sum(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.0

    fprs = np.array([np.sum(probs[neg] >= t) / n_neg for t in thresholds])
    tprs = np.array([np.sum(probs[pos] >= t) / n_pos for t in thresholds])

    # Trapezoidal rule across unequal strip widths: sum( (x_{i+1} - x_i) * (y_i + y_{i+1}) / 2 )
    widths = np.diff(fprs)
    avg_heights = 0.5 * (tprs[:-1] + tprs[1:])
    return float(np.sum(widths * avg_heights))


def evaluate_model(X: np.ndarray, y: np.ndarray, protected: np.ndarray, w: np.ndarray, threshold: float = 0.5):
    """Evaluate loss, accuracy, fraud recall, ROC-AUC (Trapezoidal), FPRs, and fairness violation."""
    p = sigmoid(X @ w)
    y_pred = (p >= threshold).astype(float)
    loss = logistic_loss(X, y, w)
    acc = float(np.mean(y_pred == y))
    pos_mask = y == 1
    recall = float(np.mean(y_pred[pos_mask] == 1.0)) if np.any(pos_mask) else 0.0
    auc = roc_auc_trapezoidal(y, p)
    fpr_overall, fpr_protected, violation = compute_fpr(X, y, protected, w, threshold)
    return {
        "loss": loss,
        "accuracy": acc,
        "fraud_recall": recall,
        "roc_auc": auc,
        "fpr_overall": fpr_overall,
        "fpr_protected": fpr_protected,
        "fairness_violation": violation,
    }


def project_onto_feasible(
    X: np.ndarray,
    y: np.ndarray,
    protected: np.ndarray,
    w_temp: np.ndarray,
    w_feas: np.ndarray,
    delta: float,
    bisect_iters: int = 25,
) -> np.ndarray:
    """
    Project w_temp back onto the feasible set {w : |FPR_prot(w) - FPR_overall(w)| <= delta}
    using bisection along the segment between a known feasible point w_feas and w_temp.
    """
    _, _, viol_temp = compute_fpr(X, y, protected, w_temp)
    if viol_temp <= delta:
        return w_temp

    low, high = 0.0, 1.0
    best_w = w_feas.copy()
    for _ in range(bisect_iters):
        mid = 0.5 * (low + high)
        w_mid = (1.0 - mid) * w_feas + mid * w_temp
        _, _, viol_mid = compute_fpr(X, y, protected, w_mid)
        if viol_mid <= delta:
            best_w = w_mid
            low = mid
        else:
            high = mid
    return best_w


def projected_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    protected: np.ndarray,
    delta: float = 0.05,
    lr: float = 0.2,
    max_iter: int = 800,
    tol: float = 1e-6,
):
    """
    Projected Gradient Descent for fairness-constrained logistic regression.
    Initializes at a feasible negative-intercept point w0 (where FPR=0, violation=0).
    """
    d = X.shape[1]
    w = np.zeros(d)
    w[0] = -3.0  # feasible starting point: predicts 0 for negatives -> FPR=0, violation=0
    w_feas = w.copy()
    losses = [logistic_loss(X, y, w)]

    for _ in range(1, max_iter + 1):
        grad = logistic_gradient(X, y, w)
        w_temp = w - lr * grad
        w_new = project_onto_feasible(X, y, protected, w_temp, w_feas, delta)

        _, _, viol_new = compute_fpr(X, y, protected, w_new)
        if viol_new <= delta:
            w_feas = w_new.copy()

        losses.append(logistic_loss(X, y, w_new))
        if np.linalg.norm(w_new - w) < tol and _ > 20:
            w = w_new
            break
        w = w_new

    return w, losses


def run_part_b(X_std_int: np.ndarray, y: np.ndarray, protected: np.ndarray, w_unconstrained: np.ndarray, out_dir: str = "."):
    """Run Part B comparison and Pareto frontier sweep."""
    unconstrained_metrics = evaluate_model(X_std_int, y, protected, w_unconstrained)

    w_constrained, _ = projected_gradient_descent(X_std_int, y, protected, delta=0.05, lr=0.2, max_iter=800)
    constrained_metrics = evaluate_model(X_std_int, y, protected, w_constrained)

    deltas = [0.01, 0.05, 0.10, 0.20]
    pareto_results = []
    for d in deltas:
        w_d, _ = projected_gradient_descent(X_std_int, y, protected, delta=d, lr=0.2, max_iter=800)
        m = evaluate_model(X_std_int, y, protected, w_d)
        m["delta"] = d
        pareto_results.append(m)

    # Plot Pareto frontier: Accuracy vs Fairness Violation
    violations = [r["fairness_violation"] for r in pareto_results]
    accuracies = [r["accuracy"] for r in pareto_results]

    plt.figure(figsize=(8, 5))
    plt.plot(violations, accuracies, "o-", linewidth=2, markersize=8, label="Constrained PGD")
    for r in pareto_results:
        plt.annotate(
            f"delta={r['delta']}",
            (r["fairness_violation"], r["accuracy"]),
            textcoords="offset points",
            xytext=(6, 6),
        )
    plt.scatter(
        [unconstrained_metrics["fairness_violation"]],
        [unconstrained_metrics["accuracy"]],
        color="red",
        marker="X",
        s=120,
        zorder=5,
        label="Unconstrained",
    )
    plt.xlabel("Fairness Violation |FPR_protected - FPR_overall|")
    plt.ylabel("Accuracy")
    plt.title("Part B.5: Pareto Frontier (Accuracy vs. Fairness Violation)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/part_b_pareto_frontier.png", dpi=150)
    plt.close()

    return {
        "unconstrained": unconstrained_metrics,
        "constrained_005": constrained_metrics,
        "pareto": pareto_results,
    }
