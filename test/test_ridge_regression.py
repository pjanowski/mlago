import sys
from pathlib import Path

import numpy as np
import pytest

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from linear_regression import LinearRegression  # noqa: E402
from ridge_regression import RidgeRegression  # noqa: E402


def test_fit_predict_flow(simple_regression_data):
    """Test basic fit and predict flow without errors."""
    X, y = simple_regression_data
    model = RidgeRegression(alpha=1.0, learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)
    predictions = model.predict(X)

    assert predictions is not None
    assert predictions.shape == (len(X),)


def test_alpha_zero_is_linear_regression(multifeature_regression_data):
    """Test that alpha=0 behaves similarly to LinearRegression."""
    X, y = multifeature_regression_data

    # Ridge with alpha=0
    ridge = RidgeRegression(alpha=0.0, learning_rate=0.1, n_iterations=1000)
    ridge.fit(X, y)
    ridge_score = ridge.score(X, y)

    # Standard linear regression
    linear = LinearRegression(learning_rate=0.1, n_iterations=1000)
    linear.fit(X, y)
    linear_score = linear.score(X, y)

    # Scores should be similar (within 5%)
    assert abs(ridge_score - linear_score) < 0.05


def test_higher_alpha_smaller_weights(multifeature_regression_data):
    """Test that higher alpha leads to smaller weight magnitudes."""
    X, y = multifeature_regression_data

    # Low regularization
    model_low = RidgeRegression(alpha=0.1, learning_rate=0.05, n_iterations=1000)
    model_low.fit(X, y)
    weights_low_norm = np.linalg.norm(model_low.weights)

    # High regularization
    model_high = RidgeRegression(alpha=10.0, learning_rate=0.01, n_iterations=1000)
    model_high.fit(X, y)
    weights_high_norm = np.linalg.norm(model_high.weights)

    # Higher alpha should lead to smaller weights
    assert weights_high_norm < weights_low_norm


@pytest.mark.parametrize("alpha", [0.0, 0.1, 1.0, 10.0])
def test_regularization_strength(alpha, multifeature_regression_data):
    """Test that model works with various regularization strengths."""
    X, y = multifeature_regression_data

    # Adjust learning rate for stability with higher alpha
    learning_rate = 0.1 if alpha < 1.0 else 0.01

    model = RidgeRegression(alpha=alpha, learning_rate=learning_rate, n_iterations=1000)
    model.fit(X, y)

    # Should achieve reasonable fit for low/medium alphas
    # High alpha (10.0) will underfit, so just check it doesn't crash
    r2 = model.score(X, y)
    if alpha <= 1.0:
        assert r2 > 0.5  # At least moderate fit
    else:
        assert r2 > 0.0  # High regularization will underfit


def test_bias_not_regularized():
    """Test that bias term exists and is learned (not regularized to zero)."""
    np.random.seed(42)
    X = np.random.randn(50, 3)
    y = 2 * X[:, 0] + 3 * X[:, 1] + 1 * X[:, 2] + 5.0  # Large bias

    # High regularization
    model = RidgeRegression(alpha=10.0, learning_rate=0.01, n_iterations=1000)
    model.fit(X, y)

    # Bias should be learned despite high regularization
    assert abs(model.bias - 5.0) < 2.0


def test_score_calculation(simple_regression_data):
    """Test that R² score is calculated correctly."""
    X, y = simple_regression_data
    model = RidgeRegression(alpha=1.0, learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    r2 = model.score(X, y)
    assert isinstance(r2, float)
    assert r2 <= 1.0  # R² can be negative for poor fits, but should be < 1


def test_single_feature():
    """Test ridge regression with single feature."""
    np.random.seed(42)
    X = np.random.randn(30, 1)
    y = 2 * X.squeeze() + 1 + np.random.randn(30) * 0.1

    model = RidgeRegression(alpha=1.0, learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    predictions = model.predict(X)
    assert predictions.shape == (30,)
