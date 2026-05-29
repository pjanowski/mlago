import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from neural_network_pytorch import ChurnPredictor, evaluate_model, train_model  # noqa: E402


def test_model_instantiation():
    """Test that ChurnPredictor can be instantiated."""
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)

    assert model is not None
    assert hasattr(model, "fc1")
    assert hasattr(model, "fc2")
    assert hasattr(model, "fc3")


def test_forward_pass_shape():
    """Test that forward pass produces correct output shape."""
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)

    # Create batch of 10 samples with 6 features
    batch_size = 10
    X = torch.randn(batch_size, 6)

    output = model.forward(X)

    assert output.shape == (batch_size, 1)


def test_forward_pass_range():
    """Test that forward pass outputs are in [0, 1] due to sigmoid."""
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)

    X = torch.randn(20, 6)
    output = model.forward(X)

    # All outputs should be in [0, 1]
    assert torch.all(output >= 0.0)
    assert torch.all(output <= 1.0)


def test_model_parameter_count():
    """Test that model has expected number of parameters."""
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)

    total_params = sum(p.numel() for p in model.parameters())

    # Expected: (6*16 + 16) + (16*8 + 8) + (8*1 + 1) = 112 + 136 + 9 = 257
    assert total_params == 257


def test_train_model_reduces_loss():
    """Test that training reduces loss."""
    torch.manual_seed(42)
    np.random.seed(42)

    # Create simple synthetic data
    X_train = torch.randn(100, 6)
    y_train = (X_train[:, 0] > 0).float().reshape(-1, 1)

    # Create DataLoader
    from torch.utils.data import DataLoader, TensorDataset

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Create model and optimizer
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Train for just 5 epochs (fast test)
    train_losses = train_model(
        model=model, train_loader=train_loader, criterion=criterion, optimizer=optimizer, n_epochs=5, verbose=False
    )

    # Loss should decrease
    assert len(train_losses) == 5
    assert train_losses[-1] < train_losses[0]


def test_evaluate_model_metrics_structure():
    """Test that evaluate_model returns correct metric structure."""
    torch.manual_seed(42)
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)

    # Create simple test data
    X_test = torch.randn(50, 6)
    y_test = torch.randint(0, 2, (50, 1)).float()

    metrics = evaluate_model(model, X_test, y_test, threshold=0.5)

    # Check structure
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "confusion_matrix" in metrics

    # Check confusion matrix structure
    cm = metrics["confusion_matrix"]
    assert "tp" in cm
    assert "tn" in cm
    assert "fp" in cm
    assert "fn" in cm


def test_model_train_eval_modes():
    """Test that model can switch between train and eval modes."""
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)

    # Check default mode
    assert model.training is True

    # Switch to eval mode
    model.eval()
    assert model.training is False

    # Switch back to train mode
    model.train()
    assert model.training is True


def test_gradient_computation():
    """Test that gradients are computed during forward-backward pass."""
    torch.manual_seed(42)
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)

    X = torch.randn(10, 6)
    y = torch.ones(10, 1)

    # Forward pass
    output = model.forward(X)

    # Compute loss
    criterion = torch.nn.BCELoss()
    loss = criterion(output, y)

    # Backward pass
    loss.backward()

    # Check that gradients exist
    for param in model.parameters():
        assert param.grad is not None


def test_different_threshold_values():
    """Test that different thresholds produce different predictions."""
    torch.manual_seed(42)
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)

    X_test = torch.randn(50, 6)
    y_test = torch.randint(0, 2, (50, 1)).float()

    # Evaluate with different thresholds
    metrics_low = evaluate_model(model, X_test, y_test, threshold=0.3)
    metrics_high = evaluate_model(model, X_test, y_test, threshold=0.7)

    # Different thresholds should give different confusion matrices
    assert (
        metrics_low["confusion_matrix"]["tp"] != metrics_high["confusion_matrix"]["tp"]
        or metrics_low["confusion_matrix"]["fp"] != metrics_high["confusion_matrix"]["fp"]
    )


def test_model_convergence_on_simple_task():
    """Test that model can learn simple linear separable task."""
    torch.manual_seed(42)
    np.random.seed(42)

    # Create linearly separable data
    X_train = torch.randn(200, 6)
    y_train = (X_train[:, 0] + X_train[:, 1] > 0).float().reshape(-1, 1)

    # Create DataLoader
    from torch.utils.data import DataLoader, TensorDataset

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Create model and optimizer
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Train for 20 epochs
    train_model(
        model=model, train_loader=train_loader, criterion=criterion, optimizer=optimizer, n_epochs=20, verbose=False
    )

    # Evaluate
    X_test = X_train[:50]
    y_test = y_train[:50]
    metrics = evaluate_model(model, X_test, y_test)

    # Should achieve reasonable accuracy on this simple task
    assert metrics["accuracy"] > 0.7
