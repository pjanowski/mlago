import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tree_search import preorder, inorder_iter, bfs
from tree import TreeNode


def test_preorder():
    root = TreeNode.from_list([1,None, 2, 3])
    in_order_list = preorder(root)
    assert in_order_list == [1,2,3]

def test_inorder_iterative():
    root = TreeNode.from_list([1,None, 2, 3])
    in_order_list = inorder_iter(root)
    assert in_order_list == [1,3,2]

def test_bfs():
    root = TreeNode.from_list([1,None, 2, 3])
    bfs_list = bfs(root)
    assert bfs_list == [1,2,3]