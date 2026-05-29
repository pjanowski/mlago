import sys
from pathlib import Path

import numpy as np
import pytest

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from linear_regression_adam import LinearRegressionWithOptimizer  # noqa: E402


def test_optimizer_selection_adam(simple_regression_data):
    """Test that optimizer='adam' creates Adam optimizer."""
    X, y = simple_regression_data
    model = LinearRegressionWithOptimizer(optimizer="adam", learning_rate=0.01, n_iterations=500)
    model.fit(X, y)

    assert model.optimizer_name == "adam"
    assert model.weights is not None
    assert model.bias is not None


def test_optimizer_selection_sgd(simple_regression_data):
    """Test that optimizer='sgd' creates SGD optimizer."""
    X, y = simple_regression_data
    model = LinearRegressionWithOptimizer(optimizer="sgd", learning_rate=0.01, n_iterations=500)
    model.fit(X, y)

    assert model.optimizer_name == "sgd"
    assert model.weights is not None
    assert model.bias is not None


def test_invalid_optimizer_raises_error():
    """Test that invalid optimizer name raises ValueError."""
    with pytest.raises(ValueError, match="Unknown optimizer"):
        model = LinearRegressionWithOptimizer(optimizer="invalid")
        X = np.array([[1.0]])
        y = np.array([1.0])
        model.fit(X, y)


def test_adam_converges_faster_than_sgd(multifeature_regression_data):
    """Test that Adam reaches lower loss earlier than SGD."""
    X, y = multifeature_regression_data

    # Train with Adam
    model_adam = LinearRegressionWithOptimizer(optimizer="adam", learning_rate=0.01, n_iterations=500)
    model_adam.fit(X, y)

    # Train with SGD (lower learning rate to be more fair)
    model_sgd = LinearRegressionWithOptimizer(optimizer="sgd", learning_rate=0.001, n_iterations=500)
    model_sgd.fit(X, y)

    # Adam should converge faster - check loss at iteration 100 instead of final
    # (final loss can be similar, but Adam gets there faster)
    assert model_adam.loss_history[99] < model_sgd.loss_history[99]


def test_loss_history_recorded():
    """Test that loss_history is populated during training."""
    np.random.seed(42)
    X = np.random.randn(30, 2)
    y = 2 * X[:, 0] + 3 * X[:, 1] + 1

    model = LinearRegressionWithOptimizer(optimizer="adam", n_iterations=100)
    model.fit(X, y)

    # Loss history should have 100 entries
    assert len(model.loss_history) == 100

    # Loss should generally decrease
    assert model.loss_history[-1] < model.loss_history[0]


def test_predict_after_fit(simple_regression_data):
    """Test predictions after fitting."""
    X, y = simple_regression_data
    model = LinearRegressionWithOptimizer(optimizer="adam", learning_rate=0.01, n_iterations=500)
    model.fit(X, y)

    predictions = model.predict(X)
    assert predictions.shape == (len(X),)


def test_score_calculation(simple_regression_data):
    """Test R² score calculation."""
    X, y = simple_regression_data
    model = LinearRegressionWithOptimizer(optimizer="adam", learning_rate=0.01, n_iterations=500)
    model.fit(X, y)

    r2 = model.score(X, y)
    assert isinstance(r2, float)
    assert r2 > 0.7  # Should achieve reasonable fit
