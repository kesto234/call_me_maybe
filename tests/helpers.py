"""Shared helpers for the tests."""

import json
import tempfile
from pathlib import Path
from typing import Any

FUNCTIONS_PATH: str = "data/input/functions_definition.json"
PROMPTS_PATH: str = "data/input/function_calling_tests.json"


class TempDir:
    """A temporary folder for writing test input files.

    Use in setUp/tearDown:
        self.tmp = TempDir()
        path = self.tmp.write_json("x.json", [...])
        self.tmp.cleanup()
    """

    def __init__(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.path: Path = Path(self._dir.name)

    def write_json(self, name: str, data: Any) -> Path:
        """Write data as JSON and return the file's path."""
        target: Path = self.path / name
        target.write_text(json.dumps(data), encoding="utf-8")
        return target

    def write_text(self, name: str, text: str) -> Path:
        """Write raw text (for invalid JSON) and return the file's path."""
        target: Path = self.path / name
        target.write_text(text, encoding="utf-8")
        return target

    def write_bytes(self, name: str, data: bytes) -> Path:
        """Write raw bytes (for invalid UTF-8) and return the file's path."""
        target: Path = self.path / name
        target.write_bytes(data)
        return target

    def cleanup(self) -> None:
        """Delete the folder and everything in it."""
        self._dir.cleanup()


def load_raw_vocab(vocab_path: str | Path) -> dict[str, int]:
    """Read vocab.json as it is stored: token string -> id."""
    with open(vocab_path, encoding="utf-8") as file:
        raw: dict[str, int] = json.load(file)
    return raw


def load_added_tokens(tokenizer_path: str | Path) -> dict[int, str]:
    """Read the special/added tokens (not in vocab.json) from tokenizer.json.

    These are ids like 151644 '<|im_start|>' and 151668 '</think>'.
    """
    with open(tokenizer_path, encoding="utf-8") as file:
        data: dict[str, Any] = json.load(file)
    return {int(t["id"]): str(t["content"]) for t in data["added_tokens"]}


def function_dict(
    name: str = "fn_test",
    parameters: dict[str, str] | None = None,
    returns: str = "number",
) -> dict[str, Any]:
    """Build one function definition in the JSON file's format."""
    params: dict[str, str] = parameters if parameters is not None else {
        "a": "number"
    }
    return {
        "name": name,
        "description": f"Description of {name}.",
        "parameters": {key: {"type": t} for key, t in params.items()},
        "returns": {"type": returns},
    }
