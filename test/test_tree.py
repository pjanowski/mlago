import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tree import TreeNode  # noqa: E402

def test_TreeNode():
    """Test tree class"""
    input_tree = [1, None, 2, 3]
    tree = TreeNode.from_list(input_tree)
    assert tree.val == 1
    assert tree.left is None
    assert tree.right.val == 2
    assert tree.to_list() == input_tree

