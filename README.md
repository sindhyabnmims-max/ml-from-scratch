# Machine Learning & Applied AI Engineering

A hands-on learning and experimentation portfolio exploring **machine learning fundamentals, neural networks, and applied AI engineering**.

This repository documents a progression from understanding algorithms through first-principles implementations to training, evaluating, and tuning models with standard ML libraries. Exercises and future projects are organized separately to keep the repository easy to navigate.

## Repository guide

| Area | Contents |
| --- | --- |
| [Fundamentals](fundamentals/) | Python implementations of regression, preprocessing, optimization and classification concepts |
| [Neural networks](neural-networks/) | Neural network concepts, PyTorch implementations and experiments (planned) |
| [Projects](projects/) | End-to-end experiments with real datasets, baselines, tuning and evaluation (planned) |
| [Applied AI](applied-ai/) | Future work on Transformers, LLM evaluation and agent observability |
| [Docs](docs/) | Notes on experiments, design decisions and results |

## Completed foundations

The existing Python exercises are preserved without algorithm changes.

| Days | Topic | Files |
| --- | --- | --- |
| 01–05 | MSE, gradient descent and linear regression | [Regression](fundamentals/regression/) |
| 06–07 | Feature standardization and train/test splits | [Preprocessing](fundamentals/preprocessing/) |
| 08 | Regularization | [Regression](fundamentals/regression/day08_regularization.py) |
| 09–10 | Logistic regression and classification metrics | [Classification](fundamentals/classification/) |

These are educational implementations; they are **not presented as production-ready packages**.

## Current learning direction

1. Develop an intuitive understanding of neural networks, forward propagation and backpropagation.
2. Use PyTorch, NumPy, pandas and scikit-learn to train models on real datasets.
3. Experiment with learning rates, architectures, regularization, optimizers and validation strategies.
4. Grow toward Transformer implementations, LLM evaluation and observable agent systems.

Planned work is labeled as such; completed project results and benchmarks will be added only after they have been run and verified.

## Running the existing exercises

Use Python 3 and run an exercise directly from the repository root, for example:

```bash
python fundamentals/classification/day10_classification_metrics.py
```

The original exercises primarily use Python's standard library. Dependencies and reproducible environments will be documented separately when library-based projects are added.

## Engineering principles

- Keep training and evaluation data separate and avoid preprocessing leakage.
- Compare models against meaningful baselines.
- Record experiments and evaluation metrics rather than reporting unverified improvements.
- Prefer small, understandable, testable steps.
- Preserve the distinction between educational exercises and deployment-ready code.

## Repository history

The initial days were built as small daily exercises. The reorganization groups those files by topic while preserving the Git history.
