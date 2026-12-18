# Group 5: Optimization Algorithms for Fraud Detection

A Python and NumPy implementation of unconstrained and fairness-constrained optimization algorithms for logistic regression, applied to a synthetic, imbalanced, and ill-conditioned fraud detection dataset.

## Overview

- **Synthetic Data Generation ([data.py](data.py))**: Generates a 1,000-sample, 10-feature binary fraud dataset featuring class imbalance (~8–10% fraud rate), collinearity, multi-scale ill-conditioning, and a binary protected attribute that induces a false-positive rate (FPR) disparity in unconstrained models.
- **Part A: Unconstrained Optimization ([part_a_unconstrained.py](part_a_unconstrained.py))**: Implements binary cross-entropy loss, gradient, and Hessian from scratch, then compares Vanilla Gradient Descent, Momentum GD, and Newton's Method. Demonstrates learning-rate sensitivity on raw ill-conditioned data, Hessian condition-number reduction via feature standardization, and convergence speedups.
- **Part B: Fairness-Constrained Optimization ([part_b_constrained.py](part_b_constrained.py))**: Enforces an FPR disparity constraint (`|FPR_protected - FPR_overall| <= delta`) using Projected Gradient Descent (PGD) with bisection-based feasibility projection, evaluates ROC-AUC via the composite trapezoidal rule, and sweeps `delta` to plot the accuracy-vs-fairness Pareto frontier.

## Project Structure

- `data.py`: Synthetic fraud dataset generator, feature standardization, and intercept utilities
- `part_a_unconstrained.py`: Unconstrained optimizers (Vanilla GD, Momentum, Newton's Method) and Part A plots
- `part_b_constrained.py`: Fairness-constrained PGD, trapezoidal ROC-AUC, and Pareto frontier plot
- `run_all.py`: CLI runner for all experiments or individual demo stages (`all`, `data`, `a`, `b`)
- `test_optimization.py`: Unit and integration tests (`unittest`)

## Usage

Run all experiments and generate plots:
```bash
python run_all.py --part all
```

Run a specific stage (`data`, `a`, or `b`):
```bash
python run_all.py --part a
```

Run the test suite:
```bash
python -m unittest test_optimization.py
```
