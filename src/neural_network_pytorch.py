"""
Simple Neural Network for Churn Prediction using PyTorch.

This example demonstrates:
1. Building a feedforward neural network with PyTorch
2. Training with mini-batch gradient descent
3. Using PyTorch's autograd for backpropagation
4. Monitoring training and validation loss
5. Comparing with logistic regression results

Neural Network Architecture:
- Input Layer: 6 features
- Hidden Layer 1: 16 neurons + ReLU activation
- Hidden Layer 2: 8 neurons + ReLU activation
- Output Layer: 1 neuron + Sigmoid activation

Why Neural Networks?
- Can learn non-linear relationships
- Automatic feature interactions
- Scalable to complex problems
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class ChurnPredictor(nn.Module):
    """
    Simple feedforward neural network for binary classification.

    Architecture:
        Input (6) → Hidden1 (16) → ReLU → Hidden2 (8) → ReLU → Output (1) → Sigmoid
    """

    def __init__(self, input_size: int = 6, hidden1_size: int = 16, hidden2_size: int = 8):
        """
        Initialize the neural network layers.

        Args:
            input_size: Number of input features
            hidden1_size: Number of neurons in first hidden layer
            hidden2_size: Number of neurons in second hidden layer
        """
        super(ChurnPredictor, self).__init__()

        # Layer 1: Input → Hidden1
        self.fc1 = nn.Linear(input_size, hidden1_size)

        # Layer 2: Hidden1 → Hidden2
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)

        # Layer 3: Hidden2 → Output
        self.fc3 = nn.Linear(hidden2_size, 1)

        # Activation functions
        self.relu = nn.ReLU()  # ReLU(x) = max(0, x)
        self.sigmoid = nn.Sigmoid()  # Sigmoid(x) = 1 / (1 + e^(-x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, input_size)

        Returns:
            Output tensor of shape (batch_size, 1) with probabilities in [0, 1]
        """
        # Pass through first hidden layer with ReLU activation
        x = self.fc1(x)  # Linear transformation
        x = self.relu(x)  # Non-linear activation

        # Pass through second hidden layer with ReLU activation
        x = self.fc2(x)
        x = self.relu(x)

        # Pass through output layer with sigmoid activation
        x = self.fc3(x)
        x = self.sigmoid(x)  # Convert to probability

        return x


def load_and_prepare_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Load the preprocessed churn data and convert to PyTorch tensors.

    Returns:
        X_train, X_test, y_train, y_test as torch tensors
    """
    # Load the CSV created by ml_pipeline_example.py
    df = pd.read_csv("customer_churn_data.csv")

    # Preprocess (same as ml_pipeline_example.py)
    # 1. Normalize age
    df["age_normalized"] = (df["age"] - df["age"].min()) / (df["age"].max() - df["age"].min())

    # 2. Standardize income
    df["income_standardized"] = (df["income"] - df["income"].mean()) / df["income"].std()

    # 3. One-hot encode subscription_type
    subscription_dummies = pd.get_dummies(df["subscription_type"], prefix="sub")
    df = pd.concat([df, subscription_dummies], axis=1)

    # 4. Select features
    feature_columns = [
        "age_normalized",
        "income_standardized",
        "usage_hours",
        "sub_Basic",
        "sub_Enterprise",
        "sub_Premium",
    ]

    X = df[feature_columns].values.astype(np.float32)
    y = df["churned"].values.astype(np.float32).reshape(-1, 1)

    # Train/test split (80/20)
    np.random.seed(42)
    n_samples = len(X)
    n_test = int(n_samples * 0.2)
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_train_tensor = torch.FloatTensor(y_train)
    y_test_tensor = torch.FloatTensor(y_test)

    return X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    n_epochs: int = 100,
    verbose: bool = True,
) -> list[float]:
    """
    Train the neural network.

    Args:
        model: Neural network model
        train_loader: DataLoader for training data
        criterion: Loss function (e.g., BCELoss)
        optimizer: Optimization algorithm (e.g., Adam)
        n_epochs: Number of training epochs
        verbose: Whether to print progress

    Returns:
        List of training losses per epoch
    """
    model.train()  # Set model to training mode
    train_losses = []

    for epoch in range(n_epochs):
        epoch_loss = 0.0

        # Mini-batch training
        for batch_X, batch_y in train_loader:
            # 1. Forward pass: compute predictions
            predictions = model(batch_X)

            # 2. Compute loss
            loss = criterion(predictions, batch_y)

            # 3. Backward pass: compute gradients
            optimizer.zero_grad()  # Clear previous gradients
            loss.backward()  # Compute gradients via backpropagation

            # 4. Update weights
            optimizer.step()

            epoch_loss += loss.item()

        # Average loss for this epoch
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Print progress every 10 epochs
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{n_epochs}], Loss: {avg_loss:.4f}")

    return train_losses


def evaluate_model(
    model: nn.Module, X: torch.Tensor, y: torch.Tensor, threshold: float = 0.5
) -> dict:
    """
    Evaluate the model and compute metrics.

    Args:
        model: Trained neural network
        X: Features
        y: True labels
        threshold: Decision threshold for classification

    Returns:
        Dictionary with metrics
    """
    model.eval()  # Set model to evaluation mode

    with torch.no_grad():  # No gradient computation needed
        # Get predictions
        y_pred_prob = model(X)
        y_pred = (y_pred_prob >= threshold).float()

        # Convert to numpy for metric calculation
        y_true = y.numpy().flatten()
        y_pred = y_pred.numpy().flatten()

        # Calculate confusion matrix components
        tp = np.sum((y_pred == 1) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))

        # Calculate metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        }


def main():
    """Run the complete neural network pipeline."""
    print("\n" + "=" * 70)
    print("NEURAL NETWORK FOR CHURN PREDICTION (PyTorch)")
    print("=" * 70)

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Load and prepare data
    print("\n--- Loading Data ---")
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]}")

    # Create DataLoader for mini-batch training
    batch_size = 32
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    print(f"Batch size: {batch_size}")
    print(f"Batches per epoch: {len(train_loader)}")

    # Initialize model
    print("\n--- Model Architecture ---")
    model = ChurnPredictor(input_size=6, hidden1_size=16, hidden2_size=8)
    print(model)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal trainable parameters: {total_params}")

    # Define loss function and optimizer
    # BCELoss = Binary Cross-Entropy Loss (same as logistic regression)
    criterion = nn.BCELoss()

    # Adam optimizer with learning rate 0.01
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    print("\n--- Training ---")
    print(f"Loss function: Binary Cross-Entropy")
    print(f"Optimizer: Adam (lr=0.01)")
    print(f"Epochs: 100\n")

    # Train the model
    train_losses = train_model(
        model=model,
        train_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        n_epochs=100,
        verbose=True,
    )

    # Evaluate on both sets
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    train_metrics = evaluate_model(model, X_train, y_train)
    test_metrics = evaluate_model(model, X_test, y_test)

    print("\n--- Training Set Performance ---")
    print(f"Accuracy:  {train_metrics['accuracy']:.4f}")
    print(f"Precision: {train_metrics['precision']:.4f}")
    print(f"Recall:    {train_metrics['recall']:.4f}")
    print(f"F1 Score:  {train_metrics['f1']:.4f}")

    print("\n--- Test Set Performance ---")
    print(f"Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall:    {test_metrics['recall']:.4f}")
    print(f"F1 Score:  {test_metrics['f1']:.4f}")

    print("\n--- Confusion Matrix (Test Set) ---")
    cm = test_metrics["confusion_matrix"]
    print(f"                Predicted")
    print(f"                0     1")
    print(f"Actual   0     {cm['tn']:3.0f}   {cm['fp']:3.0f}")
    print(f"         1     {cm['fn']:3.0f}   {cm['tp']:3.0f}")

    print("\n" + "=" * 70)
    print("COMPARISON WITH LOGISTIC REGRESSION")
    print("=" * 70)
    print("\nLogistic Regression (from ml_pipeline_example.py):")
    print("  Test Accuracy: 0.8000, Precision: 0.6667, Recall: 0.1538, F1: 0.2500")
    print(f"\nNeural Network (this model):")
    print(
        f"  Test Accuracy: {test_metrics['accuracy']:.4f}, "
        f"Precision: {test_metrics['precision']:.4f}, "
        f"Recall: {test_metrics['recall']:.4f}, "
        f"F1: {test_metrics['f1']:.4f}"
    )

    print("\n--- Key Observations ---")
    print("• Neural networks can learn non-linear patterns")
    print("• More parameters allow for complex decision boundaries")
    print("• Mini-batch training is more efficient than full-batch")
    print("• PyTorch handles backpropagation automatically")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
