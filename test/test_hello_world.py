import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hello_world import hello_world  # noqa: E402

def test_hello_world():
    """Test that hello_world returns the expected message."""
    assert hello_world() == "Hello, World!"


def test_hello_world_type():
    """Test that hello_world returns a string."""
    assert isinstance(hello_world(), str)
