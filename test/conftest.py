"""Shared test fixtures for ML modules."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def simple_regression_data():
    """Small linear dataset: y = 2x + 1 + noise."""
    np.random.seed(42)
    X = np.random.randn(30, 1)
    y = 2 * X.squeeze() + 1 + np.random.randn(30) * 0.1
    return X, y


@pytest.fixture
def multifeature_regression_data():
    """Small multi-feature dataset: y = 3x1 + 2x2 + 1 + noise."""
    np.random.seed(42)
    X = np.random.randn(40, 2)
    y = 3 * X[:, 0] + 2 * X[:, 1] + 1 + np.random.randn(40) * 0.1
    return X, y


@pytest.fixture
def binary_classification_data():
    """Small 2-class dataset with clear separation."""
    np.random.seed(42)
    X_class0 = np.random.randn(25, 2) - 1.5
    X_class1 = np.random.randn(25, 2) + 1.5
    X = np.vstack([X_class0, X_class1])
    y = np.concatenate([np.zeros(25), np.ones(25)])
    indices = np.random.permutation(50)
    return X[indices], y[indices]


@pytest.fixture
def clustering_data():
    """Small 3-cluster dataset with clear separation."""
    np.random.seed(42)
    cluster1 = np.random.randn(15, 2) * 0.5
    cluster2 = np.random.randn(15, 2) * 0.5 + np.array([5, 5])
    cluster3 = np.random.randn(15, 2) * 0.5 + np.array([5, 0])
    return np.vstack([cluster1, cluster2, cluster3])
