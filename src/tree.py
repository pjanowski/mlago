from __future__ import annotations
from collections import deque
from typing import Optional


class TreeNode:
    """Binary tree node for LeetCode-style problems."""

    def __init__(self, val: int = 0, left: Optional[TreeNode] = None, right: Optional[TreeNode] = None):
        self.val = val
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"TreeNode({self.val})"

    @staticmethod
    def from_list(values: list[int | None]) -> Optional[TreeNode]:
        """
        Build a tree from a LeetCode-style level-order list.

        Example: [1, None, 2, 3] creates:
            1
             \
              2
             /
            3
        """
        if not values or values[0] is None:
            return None

        root = TreeNode(values[0])
        queue = deque([root])
        i = 1

        while queue and i < len(values):
            node = queue.popleft()

            # Left child
            if i < len(values):
                if values[i] is not None:
                    node.left = TreeNode(values[i])
                    queue.append(node.left)
                i += 1

            # Right child
            if i < len(values):
                if values[i] is not None:
                    node.right = TreeNode(values[i])
                    queue.append(node.right)
                i += 1

        return root

    def to_list(self) -> list[int | None]:
        """Serialize tree back to LeetCode-style level-order list."""
        result: list[int | None] = []
        queue = deque([self])

        while queue:
            node = queue.popleft()
            if node:
                result.append(node.val)
                queue.append(node.left)
                queue.append(node.right)
            else:
                result.append(None)

        # Remove trailing Nones
        while result and result[-1] is None:
            result.pop()

        return result


# def bfs(root: Optional[TreeNode]) -> list[int]:
#     """Breadth-first search traversal of a binary tree."""
#     if not root:
#         return []

#     result = []
#     queue = deque([root])

#     while queue:
#         node = queue.popleft()
#         result.append(node.val)

#         if node.left:
#             queue.append(node.left)
#         if node.right:
#             queue.append(node.right)

#     return result


# def dfs_preorder(root: Optional[TreeNode]) -> list[int]:
#     """Depth-first search (preorder): root -> left -> right."""
#     if not root:
#         return []
#     return [root.val] + dfs_preorder(root.left) + dfs_preorder(root.right)


# def dfs_inorder(root: Optional[TreeNode]) -> list[int]:
#     """Depth-first search (inorder): left -> root -> right."""
#     if not root:
#         return []
#     return dfs_inorder(root.left) + [root.val] + dfs_inorder(root.right)


# def dfs_postorder(root: Optional[TreeNode]) -> list[int]:
#     """Depth-first search (postorder): left -> right -> root."""
#     if not root:
#         return []
#     return dfs_postorder(root.left) + dfs_postorder(root.right) + [root.val]


def main():
    """Main entry point with example usage."""
    # Example: [1, None, 2, 3]
    #     1
    #      \
    #       2
    #      /
    #     3
    tree = TreeNode.from_list([1, None, 2, 3])
    print (f"Tree:      {tree}")
    # print(f"BFS:       {bfs(tree)}")
    # print(f"Preorder:  {dfs_preorder(tree)}")
    # print(f"Inorder:   {dfs_inorder(tree)}")
    # print(f"Postorder: {dfs_postorder(tree)}")
    # print(f"To list:   {tree.to_list()}")


if __name__ == "__main__":
    main()