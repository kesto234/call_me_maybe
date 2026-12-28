"""Mapping between token ids and the text they represent."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _build_byte_decoder() -> dict[str, int]:
    """Return the byte-level BPE table: stored character -> raw byte.

    Byte-level BPE (GPT-2, Qwen) stores each of the 256 byte values as a
    printable character so vocab.json stays readable. A space is stored
    as 'Ġ', a newline as 'Ċ', and the UTF-8 bytes of 'é' as 'Ã©'. This
    rebuilds that table in reverse so tokens can be turned into real text.

    Returns:
        A dict from each stored character to the byte it stands for.
    """
    byte_values: list[int] = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    code_points: list[int] = byte_values[:]
    shift: int = 0
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            code_points.append(256 + shift)
            shift += 1
    return {chr(cp): byte for byte, cp in zip(byte_values, code_points)}


_BYTE_DECODER: dict[str, int] = _build_byte_decoder()


def _token_to_text(token: str) -> str | None:
    """Convert one stored vocab.json token to its real text.

    Args:
        token: The token as written in vocab.json, e.g. 'Ġsum'.

    Returns:
        The decoded text, e.g. ' sum', or None when the token is only part
        of a multi-byte character and is not valid UTF-8 on its own.
    """
    try:
        raw: bytes = bytes(_BYTE_DECODER[char] for char in token)
        return raw.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


class Vocabulary(BaseModel):
    """Two-way lookup between token ids and their text.

    Built once at startup. The generation step uses it to know what text
    each candidate token would add (to decide which tokens are allowed).

    Attributes:
        id_to_text: Token id -> decoded text, for every token that is
            valid UTF-8 on its own.
        size: Number of logits the model returns. This is larger than
            vocab.json, because special tokens such as <|im_start|> are
            not in the file. Ids in [0, size) without text are invalid.
    """

    model_config = ConfigDict(frozen=True)

    id_to_text: dict[int, str]
    size: int = Field(gt=0)

    @model_validator(mode="after")
    def _ids_in_range(self) -> "Vocabulary":
        """Check every token id fits in the model's logits."""
        if not self.id_to_text:
            raise ValueError("Vocabulary contains no usable tokens")
        if min(self.id_to_text) < 0 or max(self.id_to_text) >= self.size:
            raise ValueError(
                f"Token ids must be in [0, {self.size}), got "
                f"[{min(self.id_to_text)}, {max(self.id_to_text)}]"
            )
        return self

    @classmethod
    def from_file(cls, vocab_path: str | Path, size: int) -> "Vocabulary":
        """Build the vocabulary from the model's vocab.json.

        Args:
            vocab_path: Path given by Small_LLM_Model.get_path_to_vocab_file.
            size: Number of logits the model returns.

        Returns:
            A validated Vocabulary.

        Raises:
            ValueError: If the file is missing, unreadable or malformed.
        """
        try:
            with open(vocab_path, encoding="utf-8") as file:
                raw: object = json.load(file)
        except OSError as error:
            raise ValueError(
                f"Cannot read vocab file {vocab_path}: {error.strerror}"
            ) from None
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Vocab file {vocab_path} is not valid JSON: {error.msg}"
            ) from None

        if not isinstance(raw, dict):
            raise ValueError(f"Vocab file {vocab_path} must hold an object")

        id_to_text: dict[int, str] = {}
        for token, token_id in raw.items():
            if not isinstance(token_id, int):
                raise ValueError(f"Token {token!r} has a non-integer id")
            text: str | None = _token_to_text(token)
            if text is not None:
                id_to_text[token_id] = text
        return cls(id_to_text=id_to_text, size=size)

    def text_of(self, token_id: int) -> str | None:
        """Return the text of a token, or None if it has no usable text."""
        return self.id_to_text.get(token_id)

    def decode(self, token_ids: list[int]) -> str:
        """Join the text of several tokens, skipping tokens without text."""
        return "".join(self.id_to_text.get(i, "") for i in token_ids)
