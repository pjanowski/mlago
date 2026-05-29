import sys
from pathlib import Path

import numpy as np
import pytest

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from logistic_regression import LogisticRegression, sigmoid  # noqa: E402


def test_sigmoid_function():
    """Test sigmoid function properties."""
    # sigmoid(0) = 0.5
    assert sigmoid(np.array([0.0]))[0] == pytest.approx(0.5, abs=1e-6)

    # sigmoid(large positive) → 1
    assert sigmoid(np.array([10.0]))[0] > 0.999

    # sigmoid(large negative) → 0
    assert sigmoid(np.array([-10.0]))[0] < 0.001


def test_fit_predict_flow(binary_classification_data):
    """Test basic fit and predict flow without errors."""
    X, y = binary_classification_data
    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)
    predictions = model.predict(X)

    assert predictions is not None
    assert predictions.shape == (len(X),)


def test_predict_proba_range(binary_classification_data):
    """Test that predicted probabilities are in [0, 1]."""
    X, y = binary_classification_data
    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)
    probabilities = model.predict_proba(X)

    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


def test_predict_labels_binary(binary_classification_data):
    """Test that predictions are only {0, 1}."""
    X, y = binary_classification_data
    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)
    predictions = model.predict(X)

    unique_predictions = np.unique(predictions)
    assert set(unique_predictions).issubset({0, 1})


def test_score_above_chance(binary_classification_data):
    """Test that model achieves better than random accuracy."""
    X, y = binary_classification_data
    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    accuracy = model.score(X, y)
    # Should be much better than 0.5 (random chance) on separable data
    assert accuracy > 0.7


def test_threshold_affects_predictions():
    """Test that different thresholds produce different predictions."""
    np.random.seed(42)
    # Create overlapping data where threshold matters
    X_class0 = np.random.randn(25, 2) - 0.5
    X_class1 = np.random.randn(25, 2) + 0.5
    X = np.vstack([X_class0, X_class1])
    y = np.concatenate([np.zeros(25), np.ones(25)])

    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    # Get probabilities to find ambiguous cases
    probabilities = model.predict_proba(X)

    # Check that we can get different predictions with different thresholds
    predictions_low = model.predict(X, threshold=0.3)
    predictions_high = model.predict(X, threshold=0.7)

    # At least some predictions should differ with overlapping data
    assert not np.array_equal(predictions_low, predictions_high)


def test_perfect_separation():
    """Test that perfectly separable data achieves high accuracy."""
    np.random.seed(42)
    # Create perfectly separable data
    X_class0 = np.random.randn(30, 2) - 3.0  # Far left
    X_class1 = np.random.randn(30, 2) + 3.0  # Far right
    X = np.vstack([X_class0, X_class1])
    y = np.concatenate([np.zeros(30), np.ones(30)])

    model = LogisticRegression(learning_rate=0.1, n_iterations=2000)
    model.fit(X, y)

    accuracy = model.score(X, y)
    assert accuracy > 0.95  # Should achieve very high accuracy


def test_multifeature_classification(multifeature_regression_data):
    """Test that model works with multiple features."""
    X, y_continuous = multifeature_regression_data
    # Convert to binary classification: y > median
    y = (y_continuous > np.median(y_continuous)).astype(int)

    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    predictions = model.predict(X)
    assert predictions.shape == (len(X),)
    assert set(np.unique(predictions)).issubset({0, 1})
