"""
Shared pytest configuration and fixtures.
"""
import sys
import os

# Ensure app package is importable from tests/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
