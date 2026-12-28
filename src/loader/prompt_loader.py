import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class PromptSpec(BaseModel):
    """A single natural-language prompt from the input file."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(
        description="Prompted string in natural English language",
    )


def prompt_loader(path: str | Path) -> list[PromptSpec]:
    """Load and validate prompts from a JSON file.

    Args:
        path: Path to the prompts JSON file.

    Returns:
        A list of validated PromptSpec objects.

    Raises:
        ValueError: If the file is missing, unreadable, or invalid.
    """
    filepath: Path = Path(path).expanduser()

    try:
        with open(filepath, encoding="utf-8") as file:
            json_raw: Any = json.load(file)
    except FileNotFoundError:
        raise ValueError(
            f"Filepath: {filepath} is not valid or doesn't exist"
        ) from None
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{filepath} contains invalid JSON format\n"
            f"Error message: {error.msg}\n"
            f"Error occurred at: {error.lineno}, {error.colno}"
        ) from None
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{filepath} has invalid utf-8 encoding\n"
            f"Error message: {error.reason}"
        ) from None

    if not isinstance(json_raw, list):
        raise ValueError(f"{filepath}: top level must be a JSON list")
    if not json_raw:
        raise ValueError(f"{filepath}: JSON list is empty")

    prompts: list[PromptSpec] = []
    for index, item in enumerate(json_raw):
        try:
            prompts.append(PromptSpec.model_validate(item))
        except ValidationError as error:
            raise ValueError(
                f"Validation error in {filepath}:\n"
                f"check data at index {index}:\n{error}"
            ) from None

    return prompts
