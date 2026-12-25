"""Root conftest: add project root to sys.path so tests can import src.* packages."""
import sys
import os

# Add current working directory to path so 'src' package is importable
cwd = os.path.dirname(os.path.abspath(__file__))
if cwd not in sys.path:
    sys.path.insert(0, cwd)
