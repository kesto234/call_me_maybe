"""Building the text the model reads before it answers.

Public API:
    PromptBuilder -- function definitions + one question -> full prompt
"""

from .builder import PromptBuilder

__all__ = ["PromptBuilder"]
