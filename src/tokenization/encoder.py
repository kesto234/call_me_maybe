"""Encoding prompt text into token ids with the llm_sdk wrapper."""

from collections.abc import Iterable

from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .vocabulary import Vocabulary


class EncodedPrompt(BaseModel):
    """One prompt after tokenization.

    Attributes:
        text: The exact string that was encoded.
        input_ids: Token ids to feed to get_logits_from_input_ids.
        tokens: Text of each token, same order and length as input_ids.
            None marks a special token or part of a multi-byte character.
    """

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)
    input_ids: list[int] = Field(min_length=1)
    tokens: list[str | None]

    @model_validator(mode="after")
    def _same_length(self) -> "EncodedPrompt":
        """Check there is exactly one token text per token id."""
        if len(self.tokens) != len(self.input_ids):
            raise ValueError(
                f"{len(self.input_ids)} ids but {len(self.tokens)} tokens"
            )
        return self


class PromptEncoder(BaseModel):
    """Turns prompt strings into token ids using the model's tokenizer.

    The tokenizing (splitting text into BPE tokens) and the encoding
    (tokens -> ids) both happen inside Small_LLM_Model.encode: the model
    can only understand ids produced by its own tokenizer, so we never
    reimplement BPE. The Vocabulary is used to show which text each id
    stands for.

    Attributes:
        model: The loaded llm_sdk model.
        vocabulary: Token id <-> text lookup for this model.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    model: Small_LLM_Model
    vocabulary: Vocabulary

    @classmethod
    def load(cls, device: str | None = None) -> "PromptEncoder":
        """Load the model and build its vocabulary.

        Args:
            device: 'cpu', 'cuda' or 'mps'. None lets the SDK choose.

        Returns:
            A ready-to-use PromptEncoder.

        Raises:
            RuntimeError: If the model or its vocab file cannot be loaded.
        """
        try:
            model: Small_LLM_Model = Small_LLM_Model(device=device)
            probe: list[int] = cls._to_id_list(model, "a")
            size: int = len(model.get_logits_from_input_ids(probe))
            vocab_path: str = model.get_path_to_vocab_file()
        except Exception as error:
            raise RuntimeError(
                f"Could not load the language model: {error}"
            ) from None
        try:
            vocabulary: Vocabulary = Vocabulary.from_file(vocab_path, size)
        except ValueError as error:
            raise RuntimeError(
                f"Could not build vocabulary: {error}"
            ) from None
        return cls(model=model, vocabulary=vocabulary)

    @staticmethod
    def _to_id_list(model: Small_LLM_Model, text: str) -> list[int]:
        """Call model.encode and turn its [1, n] tensor into a list."""
        return [int(i) for i in model.encode(text)[0].tolist()]

    def encode(self, text: str) -> EncodedPrompt:
        """Encode one string as a whole.

        Always encode the complete string in one call: BPE depends on the
        surrounding text, so '2 and 3' encoded at once gives different ids
        than '2', 'and', '3' encoded separately.

        Args:
            text: The string to encode (usually the full prompt).

        Returns:
            The EncodedPrompt with ids and their token texts.

        Raises:
            ValueError: If the text is empty or encodes to no tokens.
        """
        if not text:
            raise ValueError("Cannot encode an empty prompt")
        ids: list[int] = self._to_id_list(self.model, text)
        if not ids:
            raise ValueError(f"Prompt {text!r} produced no tokens")
        tokens: list[str | None] = [self.vocabulary.text_of(i) for i in ids]
        return EncodedPrompt(text=text, input_ids=ids, tokens=tokens)

    def encode_all(self, texts: Iterable[str]) -> list[EncodedPrompt]:
        """Encode several strings, each one separately and whole."""
        return [self.encode(text) for text in texts]
