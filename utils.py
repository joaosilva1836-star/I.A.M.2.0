"""Shared utility functions for I.A.M."""

from datetime import datetime


def generate_session_id() -> str:
    """Generate a timestamped session identifier."""
    return f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
