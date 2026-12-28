"""Building the full text the model reads before it answers."""

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from ..loader.json_loader import FunctionDefinition

IM_START: str = "<|im_start|>"
IM_END: str = "<|im_end|>"
EMPTY_THINK: str = "<think>\n\n</think>\n\n"

DEFAULT_INSTRUCTIONS: str = (
    "You choose the one function that answers the user's request "
    "and extract its arguments from the request."
)

# Any Qwen special-token marker, e.g. <|im_end|> or <|endoftext|>.
_SPECIAL_TOKEN: re.Pattern[str] = re.compile(r"<\|[^|<>]*\|>")


class PromptBuilder(BaseModel):
    """Turns function definitions and one question into the model's input.

    The output uses Qwen's chat format and stops right where the answer
    begins; everything after that point is written by the decoder.

    Attributes:
        functions: The functions the model may choose from.
        instructions: The task description at the top of the prompt.
    """

    model_config = ConfigDict(frozen=True)

    functions: list[FunctionDefinition] = Field(min_length=1)
    instructions: str = Field(default=DEFAULT_INSTRUCTIONS, min_length=1)

    _system_block: str = PrivateAttr(default="")

    def model_post_init(self, context: Any) -> None:
        """Build the system block once, right after validation."""
        self._system_block = (
            f"{IM_START}system\n"
            f"{self.instructions}\n"
            f"Available functions:\n"
            f"{self._format_function_list()}{IM_END}\n"
        )

    @property
    def system_block(self) -> str:
        """The fixed part of the prompt, shared by every question."""
        return self._system_block

    @staticmethod
    def _format_function(fn: FunctionDefinition) -> str:
        """Describe one function on a single line.

        Example:
            '- fn_add_numbers(a: number, b: number) -> number: Add ...'
        """
        params: str = ", ".join(
            f"{name}: {spec.param_type}"
            for name, spec in fn.parameters.items()
        )
        return (
            f"- {fn.name}({params}) -> {fn.returns.return_type}: "
            f"{fn.description}"
        )

    def _format_function_list(self) -> str:
        """All functions, one line each, in file order."""
        return "\n".join(self._format_function(fn) for fn in self.functions)

    def build(self, question: str) -> str:
        """Return the full prompt for one question.

        Args:
            question: The user's request in natural language.

        Returns:
            System block + user turn + the start of the assistant turn.

        Raises:
            ValueError: If the question is empty or contains a special
                token marker such as <|im_end|>, which would break the
                chat structure.
        """
        text: str = question.strip()
        if not text:
            raise ValueError("Cannot build a prompt from an empty question")
        marker: re.Match[str] | None = _SPECIAL_TOKEN.search(text)
        if marker is not None:
            raise ValueError(
                f"Question contains the reserved marker {marker.group()!r}"
            )
        return (
            f"{self._system_block}"
            f"{IM_START}user\n{text}{IM_END}\n"
            f"{IM_START}assistant\n{EMPTY_THINK}"
        )
