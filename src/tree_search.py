from tree import TreeNode
from collections import deque

def preorder(root:TreeNode) -> list:
    """Return a hello world message."""
    if not root:
        return []
    
    return [root.val] + preorder(root.left) + preorder(root.right)
        
def inorder_iter(root:TreeNode) -> list:
    stack = deque()
    stack.appendleft(root)
    res = []

    while stack:
        c=stack.popleft()
        if not c:
            continue
        elif isinstance(c,int):
            res += [c]
        else:
            stack.appendleft(c.right)
            stack.appendleft(c.val)
            stack.appendleft(c.left)

    return res




def bfs(root: TreeNode) -> list:
    res = []
    q = deque()
    q.append(root)

    while q:
        c = q.pop()
        if not c:
            continue
        else:
            res.append(c.val)
            q.append(c.left)
            q.append(c.right)
    return res

# def main():
#     """Main entry point."""
#     print(hello_world())


# if __name__ == "__main__":
#     main()
