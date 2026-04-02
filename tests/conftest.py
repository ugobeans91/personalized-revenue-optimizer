"""
conftest.py — pytest configuration and shared fixtures.

Ensures the project root is on sys.path so all `app.*` imports resolve
whether tests are run via `pytest` or `python tests/run_tests.py`.
"""
import sys
from pathlib import Path

# Project root (one level above /tests)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
