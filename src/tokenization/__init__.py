"""Turning prompt text into token ids, and token ids back into text.

Public API:
    Vocabulary     -- token id <-> text mapping built from vocab.json
    EncodedPrompt  -- one prompt with its token ids and token texts
    PromptEncoder  -- wraps Small_LLM_Model and produces EncodedPrompts
"""

from .encoder import EncodedPrompt, PromptEncoder
from .vocabulary import Vocabulary

__all__ = ["EncodedPrompt", "PromptEncoder", "Vocabulary"]
