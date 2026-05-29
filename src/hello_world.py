from __future__ import annotations
from collections import deque
from typing import Optional

def hello_world():
    """Return a hello world message."""
    return "Hello, World!"


def main():
    """Main entry point."""
    print(hello_world())


if __name__ == "__main__":
    main()



#pytest -k "tree"