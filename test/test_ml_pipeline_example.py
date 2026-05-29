import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ml_pipeline_example import (  # noqa: E402
    calculate_metrics,
    create_synthetic_dataset,
    preprocess_data,
    train_test_split,
)


def test_create_synthetic_dataset():
    """Test that synthetic dataset is created with correct structure."""
    df = create_synthetic_dataset(n_samples=100, random_state=42)

    # Check it's a DataFrame
    assert isinstance(df, pd.DataFrame)

    # Check shape
    assert df.shape == (100, 5)

    # Check columns
    expected_columns = ["age", "income", "subscription_type", "usage_hours", "churned"]
    assert list(df.columns) == expected_columns


def test_dataset_age_range():
    """Test that age values are in expected range."""
    df = create_synthetic_dataset(n_samples=100, random_state=42)

    assert df["age"].min() >= 18
    assert df["age"].max() < 70


def test_dataset_subscription_types():
    """Test that subscription_type has expected values."""
    df = create_synthetic_dataset(n_samples=100, random_state=42)

    expected_types = {"Basic", "Premium", "Enterprise"}
    assert set(df["subscription_type"].unique()).issubset(expected_types)


def test_dataset_churned_is_binary():
    """Test that churned column has binary values."""
    df = create_synthetic_dataset(n_samples=100, random_state=42)

    assert set(df["churned"].unique()).issubset({0, 1})


def test_dataset_reproducibility():
    """Test that same random_state produces same data."""
    df1 = create_synthetic_dataset(n_samples=50, random_state=42)
    df2 = create_synthetic_dataset(n_samples=50, random_state=42)

    pd.testing.assert_frame_equal(df1, df2)


def test_preprocess_data():
    """Test preprocessing function returns correct shapes."""
    df = create_synthetic_dataset(n_samples=100, random_state=42)
    X, y = preprocess_data(df)

    # Check types
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)

    # Check shapes
    assert X.shape == (100, 6)  # 6 features after preprocessing
    assert y.shape == (100,)


def test_normalization_bounds():
    """Test that age normalization produces values in [0, 1]."""
    df = create_synthetic_dataset(n_samples=100, random_state=42)
    X, y = preprocess_data(df)

    # First feature should be normalized age
    age_normalized = X[:, 0]
    assert np.all(age_normalized >= 0.0)
    assert np.all(age_normalized <= 1.0)


def test_standardization_properties():
    """Test that income standardization has mean≈0, std≈1."""
    df = create_synthetic_dataset(n_samples=200, random_state=42)
    X, y = preprocess_data(df)

    # Second feature should be standardized income
    income_standardized = X[:, 1]
    assert abs(np.mean(income_standardized)) < 0.1
    assert abs(np.std(income_standardized) - 1.0) < 0.1


def test_one_hot_encoding_sum():
    """Test that one-hot encoded columns sum to 1 for each row."""
    df = create_synthetic_dataset(n_samples=100, random_state=42)
    X, y = preprocess_data(df)

    # Last 3 features are one-hot encoded subscription types
    one_hot_cols = X[:, 3:]
    row_sums = np.sum(one_hot_cols, axis=1)

    # Each row should sum to 1
    assert np.allclose(row_sums, 1.0)


def test_train_test_split_ratios():
    """Test that train/test split respects the test_size ratio."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = np.random.randint(0, 2, 100)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Check split ratios
    assert len(X_test) == 20
    assert len(X_train) == 80


def test_train_test_split_no_leakage():
    """Test that train and test sets don't overlap."""
    np.random.seed(42)
    X = np.arange(100).reshape(-1, 1)
    y = np.arange(100)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # No overlap in y values (since y = 0 to 99)
    train_set = set(y_train)
    test_set = set(y_test)
    assert len(train_set.intersection(test_set)) == 0


def test_calculate_metrics_all_correct():
    """Test metrics when all predictions are correct."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_calculate_metrics_all_wrong():
    """Test metrics when all predictions are wrong."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["accuracy"] == 0.0


def test_confusion_matrix_components():
    """Test that confusion matrix components sum to total samples."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 0, 1])

    metrics = calculate_metrics(y_true, y_pred)
    cm = metrics["confusion_matrix"]

    total = cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"]
    assert total == len(y_true)


def test_full_pipeline_runs():
    """Test that full pipeline runs without errors."""
    # Create small dataset
    df = create_synthetic_dataset(n_samples=50, random_state=42)

    # Preprocess
    X, y = preprocess_data(df)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Check all steps completed
    assert X_train.shape[0] == 40
    assert X_test.shape[0] == 10
    assert X_train.shape[1] == 6
