import sys
from pathlib import Path

import numpy as np
import pytest

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from linear_regression import LinearRegression  # noqa: E402


def test_fit_predict_flow(simple_regression_data):
    """Test basic fit and predict flow without errors."""
    X, y = simple_regression_data
    model = LinearRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)
    predictions = model.predict(X)

    assert predictions is not None
    assert predictions.shape == (len(X),)


def test_learned_parameters_reasonable(simple_regression_data):
    """Test that learned parameters are close to true values (y = 2x + 1)."""
    X, y = simple_regression_data
    model = LinearRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    # Check parameters are learned (not None)
    assert model.weights is not None
    assert model.bias is not None

    # Check approximate correctness (within 20% due to noise)
    assert abs(model.weights[0] - 2.0) < 0.4
    assert abs(model.bias - 1.0) < 0.4


def test_score_improves_with_training(simple_regression_data):
    """Test that R² score improves with more training iterations."""
    X, y = simple_regression_data

    # Train with few iterations
    model_few = LinearRegression(learning_rate=0.1, n_iterations=10)
    model_few.fit(X, y)
    score_few = model_few.score(X, y)

    # Train with many iterations
    model_many = LinearRegression(learning_rate=0.1, n_iterations=1000)
    model_many.fit(X, y)
    score_many = model_many.score(X, y)

    # More training should give better score
    assert score_many > score_few


def test_predict_shape():
    """Test that prediction output shape matches input samples."""
    np.random.seed(42)
    X = np.random.randn(20, 3)
    y = np.random.randn(20)

    model = LinearRegression()
    model.fit(X, y)
    predictions = model.predict(X)

    assert predictions.shape == (20,)


@pytest.mark.parametrize("learning_rate", [0.001, 0.01, 0.1])
def test_different_learning_rates(learning_rate, simple_regression_data):
    """Test that different learning rates all lead to convergence."""
    X, y = simple_regression_data
    model = LinearRegression(learning_rate=learning_rate, n_iterations=1000)
    model.fit(X, y)

    # All should achieve reasonable R² (>0.8)
    r2 = model.score(X, y)
    assert r2 > 0.8


def test_single_sample_fit():
    """Test that model handles single sample edge case."""
    np.random.seed(42)
    X = np.array([[1.0]])
    y = np.array([2.0])

    model = LinearRegression(learning_rate=0.01, n_iterations=100)
    model.fit(X, y)

    # Should not crash and should produce prediction
    prediction = model.predict(X)
    assert prediction.shape == (1,)


def test_zero_iterations():
    """Test that with zero iterations, parameters stay at initialization."""
    np.random.seed(42)
    X = np.random.randn(10, 2)
    y = np.random.randn(10)

    model = LinearRegression(learning_rate=0.1, n_iterations=0)
    model.fit(X, y)

    # Parameters should be initialized (zeros or near-zeros)
    assert model.weights is not None
    assert model.bias is not None


def test_perfect_fit_zero_noise():
    """Test that perfect linear data achieves R² ≈ 1.0."""
    np.random.seed(42)
    X = np.random.randn(50, 2)
    # Perfect linear relationship: y = 3*x1 + 2*x2 + 1 (no noise)
    y = 3 * X[:, 0] + 2 * X[:, 1] + 1

    model = LinearRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    r2 = model.score(X, y)
    assert r2 > 0.99  # Nearly perfect fit
