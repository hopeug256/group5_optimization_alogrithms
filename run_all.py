"""Run Part A and Part B experiments (all together or per presentation demo stage)."""

import argparse
import os
import numpy as np

from data import generate_fraud_dataset, standardize_features, add_intercept
from part_a_unconstrained import run_part_a, newton_method
from part_b_constrained import run_part_b


def main():
    parser = argparse.ArgumentParser(description="Run Group 5 Optimization experiments.")
    parser.add_argument(
        "--part",
        choices=["all", "data", "a", "b"],
        default="all",
        help="Run 'all' (default), or a single presentation demo stage: 'data', 'a', or 'b'.",
    )
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.abspath(__file__))
    X_raw, y, protected = generate_fraud_dataset(n_samples=1000, n_features=10, seed=42)

    if args.part in ("all", "data"):
        print("=== Dataset Summary ===")
        print(f"Samples: {X_raw.shape[0]}, Features: {X_raw.shape[1]}")
        print(f"Fraud rate (y=1): {np.mean(y):.4f}")
        print(f"Protected group rate (g=1): {np.mean(protected):.4f}")
        if args.part == "data":
            col_stds = np.std(X_raw, axis=0)
            print(f"Raw feature std range: min={col_stds.min():.4f}, max={col_stds.max():.4f} ({col_stds.max()/col_stds.min():.1f}x scale gap)")
            return
        print()

    res_a = None
    if args.part in ("all", "a"):
        res_a = run_part_a(X_raw, y, out_dir=out_dir)
        print("=== Part A: Learning Rate Sensitivity (Raw Data) ===")
        for lr, info in res_a["lr_results"].items():
            print(f"  lr={lr:<6} | iters={info['iters']:<4} | final_loss={info['final_loss']:.6f} | diverged={info['diverged']}")

        print("\n=== Part A: Hessian Condition Number ===")
        print(f"  Raw Hessian cond:          {res_a['cond_raw']:.4e}")
        print(f"  Standardized Hessian cond: {res_a['cond_std']:.4f}")

        print("\n=== Part A: Convergence Comparison ===")
        print(f"  Vanilla GD (raw, lr=0.001): {res_a['gd_raw_iters']} iters, loss={res_a['gd_raw_loss']:.6f}")
        print(f"  Vanilla GD (std, lr=0.1):   {res_a['gd_std_iters']} iters, loss={res_a['gd_std_loss']:.6f}")
        print(f"  Momentum (std, lr=0.1):     {res_a['mom_std_iters']} iters, loss={res_a['mom_std_loss']:.6f}")
        print(f"  Newton's Method (std):      {res_a['newt_std_iters']} iters, loss={res_a['newt_std_loss']:.6f}")
        if args.part == "a":
            return

    if args.part in ("all", "b"):
        if res_a is not None:
            X_std_int = res_a["X_std_int"]
            w_unconstrained = res_a["w_unconstrained"]
        else:
            X_std, _, _ = standardize_features(X_raw)
            X_std_int = add_intercept(X_std)
            w_unconstrained, _ = newton_method(X_std_int, y, tol=1e-8, max_iter=50)

        res_b = run_part_b(X_std_int, y, protected, w_unconstrained, out_dir=out_dir)
        prefix = "\n" if args.part == "all" else ""
        print(f"{prefix}=== Part B: Unconstrained vs. Constrained (delta=0.05) ===")
        for name, m in [("Unconstrained", res_b["unconstrained"]), ("Constrained (0.05)", res_b["constrained_005"])]:
            print(
                f"  {name:<18} | loss={m['loss']:.6f} | acc={m['accuracy']:.4f} | "
                f"recall={m['fraud_recall']:.4f} | auc={m['roc_auc']:.4f} | "
                f"FPR_all={m['fpr_overall']:.4f} | FPR_prot={m['fpr_protected']:.4f} | viol={m['fairness_violation']:.4f}"
            )

        print("\n=== Part B: Pareto Frontier Sweep ===")
        for r in res_b["pareto"]:
            print(
                f"  delta={r['delta']:<4} | viol={r['fairness_violation']:.4f} | "
                f"acc={r['accuracy']:.4f} | loss={r['loss']:.6f} | recall={r['fraud_recall']:.4f} | auc={r['roc_auc']:.4f}"
            )


if __name__ == "__main__":
    main()
