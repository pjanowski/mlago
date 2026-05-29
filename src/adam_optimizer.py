"""
Adam Optimizer (Adaptive Moment Estimation) implementation from scratch.

Adam is one of the most popular optimization algorithms in deep learning.
It combines ideas from two other optimizers:
1. Momentum: Uses exponentially decaying average of past gradients
2. RMSprop: Uses exponentially decaying average of past squared gradients

Key features:
- Adaptive learning rates for each parameter
- Fast convergence
- Works well with sparse gradients
- Robust to choice of hyperparameters

Algorithm for each parameter w:
1. Compute gradient: g = dL/dw
2. Update first moment (momentum): m = β₁ * m + (1 - β₁) * g
3. Update second moment (variance): v = β₂ * v + (1 - β₂) * g²
4. Bias correction: m_hat = m / (1 - β₁^t), v_hat = v / (1 - β₂^t)
5. Update parameter: w = w - α * m_hat / (sqrt(v_hat) + ε)

Where:
- α (alpha/lr): Learning rate (typically 0.001)
- β₁ (beta1): Decay rate for first moment (typically 0.9)
- β₂ (beta2): Decay rate for second moment (typically 0.999)
- ε (epsilon): Small constant to prevent division by zero (typically 1e-8)
- t: Time step (iteration number)
"""

import numpy as np
from typing import List, Tuple


class Adam:
    """
    Adam optimizer for gradient-based optimization.

    Example:
        >>> # Optimize a simple function: f(x) = x^2
        >>> x = np.array([5.0])
        >>> optimizer = Adam(learning_rate=0.1)
        >>> for _ in range(100):
        ...     gradient = 2 * x  # df/dx = 2x
        ...     x = optimizer.update(x, gradient)
        >>> print(x)  # Should be close to 0
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        """
        Initialize Adam optimizer.

        Args:
            learning_rate: Step size (α). Controls how much to update parameters
            beta1: Exponential decay rate for first moment estimates (momentum)
                   Higher values (closer to 1) = more smoothing
            beta2: Exponential decay rate for second moment estimates (variance)
                   Higher values (closer to 1) = more smoothing
            epsilon: Small constant to prevent division by zero
        """
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        # State variables (will be initialized on first update)
        self.m = None  # First moment (mean of gradients)
        self.v = None  # Second moment (variance of gradients)
        self.t = 0  # Time step

    def update(self, params: np.ndarray, gradients: np.ndarray) -> np.ndarray:
        """
        Update parameters using Adam algorithm.

        Args:
            params: Current parameters (any shape)
            gradients: Gradients with respect to parameters (same shape as params)

        Returns:
            Updated parameters (same shape as params)
        """
        # Initialize moment estimates on first call
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)

        # Increment time step
        self.t += 1

        # Update biased first moment estimate (momentum)
        # m_t = β₁ * m_(t-1) + (1 - β₁) * g_t
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradients

        # Update biased second moment estimate (variance)
        # v_t = β₂ * v_(t-1) + (1 - β₂) * g_t²
        self.v = self.beta2 * self.v + (1 - self.beta2) * (gradients**2)

        # Compute bias-corrected first moment estimate
        # Without bias correction, moments are biased toward zero initially
        # m_hat_t = m_t / (1 - β₁^t)
        m_hat = self.m / (1 - self.beta1**self.t)

        # Compute bias-corrected second moment estimate
        # v_hat_t = v_t / (1 - β₂^t)
        v_hat = self.v / (1 - self.beta2**self.t)

        # Update parameters
        # θ_t = θ_(t-1) - α * m_hat_t / (sqrt(v_hat_t) + ε)
        params = params - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

        return params

    def reset(self):
        """Reset optimizer state (useful when starting a new optimization)."""
        self.m = None
        self.v = None
        self.t = 0


class SGD:
    """
    Standard Stochastic Gradient Descent (for comparison).

    Simple update rule: params = params - learning_rate * gradients
    """

    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate

    def update(self, params: np.ndarray, gradients: np.ndarray) -> np.ndarray:
        return params - self.learning_rate * gradients

    def reset(self):
        pass


def rosenbrock(x: np.ndarray) -> float:
    """
    Rosenbrock function: f(x, y) = (1-x)² + 100(y-x²)²

    This is a classic optimization test function with a narrow valley.
    Global minimum: f(1, 1) = 0

    Args:
        x: Point [x, y]

    Returns:
        Function value
    """
    return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2


def rosenbrock_gradient(x: np.ndarray) -> np.ndarray:
    """
    Gradient of Rosenbrock function.

    df/dx = -2(1-x) - 400x(y-x²)
    df/dy = 200(y-x²)

    Args:
        x: Point [x, y]

    Returns:
        Gradient [df/dx, df/dy]
    """
    dx = -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2)
    dy = 200 * (x[1] - x[0] ** 2)
    return np.array([dx, dy])


def optimize_function(
    optimizer,
    initial_point: np.ndarray,
    gradient_fn,
    n_iterations: int = 1000,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Optimize a function using the given optimizer.

    Args:
        optimizer: Optimizer instance (Adam or SGD)
        initial_point: Starting point
        gradient_fn: Function that computes gradients
        n_iterations: Number of optimization steps

    Returns:
        Final point and trajectory (list of points)
    """
    point = initial_point.copy()
    trajectory = [point.copy()]

    for _ in range(n_iterations):
        gradient = gradient_fn(point)
        point = optimizer.update(point, gradient)
        trajectory.append(point.copy())

    return point, trajectory


def main():
    """Compare Adam optimizer with standard SGD on Rosenbrock function."""
    print("=" * 70)
    print("Optimizing Rosenbrock Function: f(x,y) = (1-x)² + 100(y-x²)²")
    print("Global minimum: (1, 1) with f(1,1) = 0")
    print("=" * 70)

    # Starting point (far from minimum)
    initial_point = np.array([-1.0, 1.0])
    n_iterations = 1000

    print(f"\nStarting point: {initial_point}")
    print(f"Starting value: {rosenbrock(initial_point):.4f}\n")

    # Optimize with Adam
    print("--- Adam Optimizer ---")
    adam = Adam(learning_rate=0.01, beta1=0.9, beta2=0.999)
    final_adam, trajectory_adam = optimize_function(
        adam, initial_point, rosenbrock_gradient, n_iterations
    )
    print(f"Final point: [{final_adam[0]:.6f}, {final_adam[1]:.6f}]")
    print(f"Final value: {rosenbrock(final_adam):.8f}")
    print(f"Distance to optimum: {np.linalg.norm(final_adam - np.array([1.0, 1.0])):.8f}")

    # Optimize with standard SGD
    print("\n--- Standard SGD ---")
    sgd = SGD(learning_rate=0.001)  # Note: much lower learning rate needed!
    final_sgd, trajectory_sgd = optimize_function(
        sgd, initial_point, rosenbrock_gradient, n_iterations
    )
    print(f"Final point: [{final_sgd[0]:.6f}, {final_sgd[1]:.6f}]")
    print(f"Final value: {rosenbrock(final_sgd):.8f}")
    print(f"Distance to optimum: {np.linalg.norm(final_sgd - np.array([1.0, 1.0])):.8f}")

    print("\n" + "=" * 70)
    print("Key observations:")
    print("1. Adam converges much closer to the optimum")
    print("2. Adam is less sensitive to learning rate choice")
    print("3. SGD requires careful tuning of learning rate")
    print("=" * 70)

    # Simple example: minimize f(x) = x²
    print("\n\n" + "=" * 70)
    print("Simple Example: Minimize f(x) = x²")
    print("=" * 70)

    x = np.array([5.0])
    optimizer = Adam(learning_rate=0.1)

    print(f"\nStarting x: {x[0]:.4f}")
    for i in range(50):
        gradient = 2 * x  # df/dx = 2x
        x = optimizer.update(x, gradient)
        if i % 10 == 0:
            print(f"Iteration {i:2d}: x = {x[0]:.6f}, f(x) = {x[0]**2:.6f}")

    print(f"\nFinal x: {x[0]:.8f} (should be close to 0)")


if __name__ == "__main__":
    main()
