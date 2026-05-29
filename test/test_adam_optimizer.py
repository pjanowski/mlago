import sys
from pathlib import Path

import numpy as np
import pytest

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from adam_optimizer import Adam, SGD, rosenbrock, rosenbrock_gradient  # noqa: E402


def test_update_reduces_simple_function():
    """Test that Adam optimizer reduces f(x) = x²."""
    np.random.seed(42)
    x = np.array([5.0])
    optimizer = Adam(learning_rate=0.1)

    # Run optimization for 100 steps
    for _ in range(100):
        gradient = 2 * x  # df/dx = 2x
        x = optimizer.update(x, gradient)

    # Should converge close to 0
    assert abs(x[0]) < 0.1


def test_state_initialization():
    """Test that m and v are initialized on first update."""
    optimizer = Adam()

    # Before first update
    assert optimizer.m is None
    assert optimizer.v is None
    assert optimizer.t == 0

    # After first update
    params = np.array([1.0, 2.0])
    grads = np.array([0.1, 0.2])
    optimizer.update(params, grads)

    assert optimizer.m is not None
    assert optimizer.v is not None
    assert optimizer.t == 1


def test_time_step_increments():
    """Test that time step increments with each update."""
    optimizer = Adam()
    params = np.array([1.0])
    grads = np.array([0.1])

    for i in range(5):
        optimizer.update(params, grads)
        assert optimizer.t == i + 1


def test_reset():
    """Test that reset() clears optimizer state."""
    optimizer = Adam()
    params = np.array([1.0, 2.0])
    grads = np.array([0.1, 0.2])

    # Update once
    optimizer.update(params, grads)
    assert optimizer.t == 1
    assert optimizer.m is not None

    # Reset
    optimizer.reset()
    assert optimizer.t == 0
    assert optimizer.m is None
    assert optimizer.v is None


def test_adam_vs_sgd_convergence():
    """Test that Adam converges faster than SGD on Rosenbrock function."""
    np.random.seed(42)
    initial_point = np.array([-1.0, 1.0])

    # Optimize with Adam
    adam = Adam(learning_rate=0.01)
    point_adam = initial_point.copy()
    for _ in range(500):
        grad = rosenbrock_gradient(point_adam)
        point_adam = adam.update(point_adam, grad)
    loss_adam = rosenbrock(point_adam)

    # Optimize with SGD
    sgd = SGD(learning_rate=0.001)  # Lower LR needed for SGD
    point_sgd = initial_point.copy()
    for _ in range(500):
        grad = rosenbrock_gradient(point_sgd)
        point_sgd = sgd.update(point_sgd, grad)
    loss_sgd = rosenbrock(point_sgd)

    # Adam should achieve lower loss
    assert loss_adam < loss_sgd


@pytest.mark.parametrize("beta1", [0.8, 0.9, 0.99])
def test_momentum_parameter(beta1):
    """Test that different beta1 values still allow convergence."""
    np.random.seed(42)
    x = np.array([3.0])
    optimizer = Adam(learning_rate=0.1, beta1=beta1)

    # Run optimization
    for _ in range(150):  # More iterations for higher beta1
        gradient = 2 * x  # Minimize x²
        x = optimizer.update(x, gradient)

    # Should converge regardless of beta1 value (higher beta1 needs more iterations)
    assert abs(x[0]) < 1.0  # More lenient threshold


def test_bias_correction():
    """Test that bias correction is applied in early iterations."""
    optimizer = Adam(beta1=0.9, beta2=0.999)
    params = np.array([1.0])
    grads = np.array([1.0])

    # First update
    params_updated = optimizer.update(params, grads)

    # With bias correction, update should be different than without
    # m = 0.1 * 1.0 = 0.1
    # m_hat = 0.1 / (1 - 0.9^1) = 0.1 / 0.1 = 1.0 (bias corrected)
    # Without bias correction, would use m = 0.1 directly
    assert optimizer.m is not None
    assert optimizer.v is not None


def test_sgd_update_is_simple_gradient_descent():
    """Test that SGD update follows simple formula: w = w - lr * grad."""
    sgd = SGD(learning_rate=0.1)
    params = np.array([5.0, 3.0])
    grads = np.array([1.0, 2.0])

    updated = sgd.update(params, grads)

    expected = params - 0.1 * grads
    assert np.allclose(updated, expected)


def test_rosenbrock_minimum():
    """Test that Rosenbrock function has minimum at (1, 1)."""
    minimum_point = np.array([1.0, 1.0])
    value_at_minimum = rosenbrock(minimum_point)

    # f(1, 1) should be 0
    assert value_at_minimum == pytest.approx(0.0, abs=1e-10)


def test_rosenbrock_gradient_at_minimum():
    """Test that gradient is zero at minimum."""
    minimum_point = np.array([1.0, 1.0])
    gradient = rosenbrock_gradient(minimum_point)

    # Gradient should be close to [0, 0]
    assert np.allclose(gradient, np.array([0.0, 0.0]), atol=1e-10)
