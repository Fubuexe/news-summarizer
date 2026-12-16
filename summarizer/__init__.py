"""Extractive news summaries, and the code used to fine-tune T5 for comparison."""

from .extractive import lead, summarize

__all__ = ["lead", "summarize"]
__version__ = "1.0.0"
