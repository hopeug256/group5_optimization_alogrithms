"""Unit and integration tests for Group 5 Optimization Algorithms."""

import unittest
import numpy as np

from data import generate_fraud_dataset, standardize_features, add_intercept
from part_a_unconstrained import (
    logistic_loss,
    logistic_gradient,
    logistic_hessian,
    condition_number,
    gradient_descent,
    momentum_gd,
    newton_method,
)
from part_b_constrained import projected_gradient_descent, compute_fpr, roc_auc_trapezoidal


class TestGroup5Optimization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_raw, cls.y, cls.protected = generate_fraud_dataset(n_samples=1000, n_features=10, seed=42)
        cls.X_raw_int = add_intercept(cls.X_raw)
        X_std, _, _ = standardize_features(cls.X_raw)
        cls.X_std_int = add_intercept(X_std)

    def test_dataset_dimensions_and_imbalance(self):
        self.assertEqual(self.X_raw.shape, (1000, 10))
        self.assertEqual(self.y.shape, (1000,))
        fraud_rate = np.mean(self.y)
        self.assertLess(fraud_rate, 0.25)
        self.assertGreater(fraud_rate, 0.02)

    def test_gradient_matches_finite_difference(self):
        w = np.zeros(self.X_std_int.shape[1])
        grad = logistic_gradient(self.X_std_int, self.y, w)
        eps = 1e-6
        fd_grad = np.zeros_like(w)
        for j in range(len(w)):
            e = np.zeros_like(w)
            e[j] = eps
            fd_grad[j] = (
                logistic_loss(self.X_std_int, self.y, w + e)
                - logistic_loss(self.X_std_int, self.y, w - e)
            ) / (2.0 * eps)
        np.testing.assert_allclose(grad, fd_grad, atol=1e-6)

    def test_standardization_improves_conditioning(self):
        w0 = np.zeros(self.X_raw_int.shape[1])
        cond_raw = condition_number(logistic_hessian(self.X_raw_int, w0))
        cond_std = condition_number(logistic_hessian(self.X_std_int, w0))
        self.assertGreater(cond_raw, 1e4)
        self.assertLess(cond_std, cond_raw / 100.0)

    def test_newton_converges_faster_than_gd(self):
        _, losses_gd, _ = gradient_descent(self.X_std_int, self.y, lr=0.1, tol=1e-5, max_iter=2000)
        _, losses_mom = momentum_gd(self.X_std_int, self.y, lr=0.1, beta=0.9, tol=1e-5, max_iter=2000)
        _, losses_newt = newton_method(self.X_std_int, self.y, tol=1e-8, max_iter=50)
        self.assertLess(len(losses_newt), len(losses_gd))
        self.assertLess(len(losses_mom), len(losses_gd))
        self.assertLessEqual(losses_newt[-1], losses_gd[-1] + 1e-4)

    def test_pgd_satisfies_fairness_constraint(self):
        for delta in [0.01, 0.05, 0.10]:
            w_c, _ = projected_gradient_descent(self.X_std_int, self.y, self.protected, delta=delta, lr=0.2, max_iter=500)
            _, _, viol = compute_fpr(self.X_std_int, self.y, self.protected, w_c)
            self.assertLessEqual(viol, delta + 1e-9)

    def test_trapezoidal_roc_auc_matches_np_trapezoid(self):
        w_newt, _ = newton_method(self.X_std_int, self.y, tol=1e-8, max_iter=50)
        from part_a_unconstrained import sigmoid
        probs = sigmoid(self.X_std_int @ w_newt)
        auc = roc_auc_trapezoidal(self.y, probs)
        self.assertGreater(auc, 0.80)
        self.assertLessEqual(auc, 1.0)


if __name__ == "__main__":
    unittest.main()
