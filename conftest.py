"""Root conftest — ensures the project root is on sys.path for all test sessions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
