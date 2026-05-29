# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python learning project focused on two main areas:
1. **Algorithms & Data Structures**: LeetCode-style problems, particularly tree data structures and search algorithms
2. **Machine Learning**: From-scratch implementations of ML algorithms using NumPy and PyTorch

The project uses modern Python (3.12+) with strict code quality tools.

## Development Setup

This project uses `uv` for dependency management.

**Install dependencies:**
```bash
uv sync
```

## Common Development Commands

**Run tests:**
```bash
pytest                    # Run all tests
pytest -v                 # Verbose output
pytest -k "tree"          # Run tests matching pattern
pytest test/test_tree.py  # Run specific test file
```

**Code formatting and linting:**
```bash
black .                   # Format code (line length: 120)
isort .                   # Sort imports
flake8                    # Lint code
mypy .                    # Type checking
```

**Run main scripts:**
```bash
# Data Structures & Algorithms
python src/tree.py        # Tree examples
python src/tree_search.py # Tree traversal demos

# Machine Learning - NumPy implementations
python src/linear_regression.py        # Linear regression with gradient descent
python src/logistic_regression.py      # Logistic regression
python src/ridge_regression.py         # Ridge (L2 regularized) regression
python src/kmeans.py                   # K-means clustering
python src/adam_optimizer.py           # Adam optimizer demo
python src/linear_regression_adam.py   # Linear regression with Adam

# Machine Learning - End-to-end pipeline
python src/ml_pipeline_example.py      # Full ML pipeline with pandas (data exploration, preprocessing, training, evaluation)

# Machine Learning - PyTorch
python src/neural_network_pytorch.py   # Neural network for churn prediction
```

## Code Quality Configuration

- **Line length**: 120 characters (black, isort, flake8)
- **Python version**: 3.12+
- **Black profile**: Used for isort to ensure consistency
- **Flake8**: Ignores E203 (whitespace before ':') and W503 (line break before binary operator) for black compatibility
- **MyPy**: Configured but allows untyped definitions (`disallow_untyped_defs = false`)

## Architecture

### Algorithms & Data Structures

**Tree modules:**
- `src/tree.py` - Binary tree implementation with LeetCode-style utilities
  - `TreeNode` class: Binary tree node with value, left, and right pointers
  - `TreeNode.from_list()`: Creates trees from level-order list representation (e.g., `[1, None, 2, 3]`)
  - `TreeNode.to_list()`: Serializes trees back to level-order list format
  - Trees use level-order representation where `None` represents missing nodes

- `src/tree_search.py` - Tree traversal algorithms
  - Inorder traversal (recursive and iterative)
  - BFS implementation (work in progress)

### Machine Learning

All ML implementations are educational - built from scratch to demonstrate understanding of algorithms.

**NumPy-based implementations:**
- `src/linear_regression.py` - Linear regression with gradient descent
- `src/logistic_regression.py` - Binary classification with sigmoid function
- `src/ridge_regression.py` - L2 regularization to prevent overfitting
- `src/kmeans.py` - Unsupervised clustering algorithm
- `src/adam_optimizer.py` - Adaptive learning rate optimizer
- `src/linear_regression_adam.py` - Combines linear regression with Adam optimizer

**ML Pipeline:**
- `src/ml_pipeline_example.py` - Complete end-to-end workflow demonstrating:
  - Data generation and exploration with pandas
  - Preprocessing techniques (normalization, standardization, one-hot encoding)
  - Train/test splitting
  - Model training and evaluation
  - Classification metrics (accuracy, precision, recall, F1, confusion matrix)
  - Use case: Customer churn prediction

**PyTorch implementations:**
- `src/neural_network_pytorch.py` - Feedforward neural network for binary classification
  - Uses PyTorch's autograd for automatic differentiation
  - Mini-batch training with DataLoader
  - Compares neural network performance with logistic regression

### Testing

- Tests are in `test/` directory
- Each test file adds `src/` to sys.path using: `sys.path.insert(0, str(Path(__file__).parent.parent / "src"))`
- Import source modules after path manipulation with `# noqa: E402` to suppress flake8 import order warnings

## Key Dependencies

- `numpy` - Array operations and mathematical functions
- `pandas` - Data manipulation and analysis
- `torch` - Deep learning framework for neural networks
- `pytest` - Testing framework
- Code quality: `black`, `isort`, `flake8`, `mypy`
