"""Tests for src/prompt/builder.py (fast, no model needed)."""

import unittest

from pydantic import ValidationError

from src.loader.json_loader import FunctionDefinition, json_loader
from src.prompt import PromptBuilder
from src.prompt.builder import EMPTY_THINK, IM_END, IM_START
from tests.helpers import FUNCTIONS_PATH, function_dict


def make_function(
    name: str = "fn_test",
    parameters: dict[str, str] | None = None,
    returns: str = "number",
) -> FunctionDefinition:
    """A FunctionDefinition built from helpers.function_dict."""
    return FunctionDefinition.model_validate(
        function_dict(name, parameters, returns)
    )


class TestFunctionFormatting(unittest.TestCase):
    """How one FunctionDefinition becomes one line of text."""

    def test_real_function_line(self) -> None:
        add: FunctionDefinition = json_loader(FUNCTIONS_PATH)[0]
        self.assertEqual(
            PromptBuilder._format_function(add),
            "- fn_add_numbers(a: number, b: number) -> number: "
            "Add two numbers together and return their sum.",
        )

    def test_parameter_order_is_kept(self) -> None:
        fn = make_function(parameters={"z": "string", "a": "boolean"})
        line: str = PromptBuilder._format_function(fn)
        self.assertIn("(z: string, a: boolean)", line)

    def test_no_parameters(self) -> None:
        fn = make_function(name="fn_now", parameters={}, returns="string")
        self.assertIn("fn_now() -> string", PromptBuilder._format_function(fn))


class TestSystemBlock(unittest.TestCase):
    """The fixed part, built once from all functions."""

    def setUp(self) -> None:
        self.defs = json_loader(FUNCTIONS_PATH)
        self.builder = PromptBuilder(functions=self.defs)

    def test_lists_every_function_in_order(self) -> None:
        block: str = self.builder.system_block
        positions = [block.index(fn.name) for fn in self.defs]
        self.assertEqual(positions, sorted(positions))

    def test_chat_structure(self) -> None:
        block: str = self.builder.system_block
        self.assertTrue(block.startswith(f"{IM_START}system\n"))
        self.assertTrue(block.endswith(f"{IM_END}\n"))

    def test_custom_instructions(self) -> None:
        builder = PromptBuilder(functions=self.defs, instructions="Pick one.")
        self.assertIn("Pick one.", builder.system_block)

    def test_not_hardcoded_to_input_file(self) -> None:
        builder = PromptBuilder(functions=[make_function(name="fn_other")])
        self.assertIn("fn_other", builder.system_block)
        self.assertNotIn("fn_add_numbers", builder.system_block)


class TestBuild(unittest.TestCase):
    """build(question): the full prompt for one question."""

    def setUp(self) -> None:
        self.builder = PromptBuilder(functions=json_loader(FUNCTIONS_PATH))

    def test_layout(self) -> None:
        prompt: str = self.builder.build("What is the sum of 2 and 3?")
        expected_tail: str = (
            f"{IM_START}user\nWhat is the sum of 2 and 3?{IM_END}\n"
            f"{IM_START}assistant\n{EMPTY_THINK}"
        )
        self.assertTrue(prompt.startswith(self.builder.system_block))
        self.assertTrue(prompt.endswith(expected_tail))

    def test_only_the_question_changes(self) -> None:
        first: str = self.builder.build("Greet shrek")
        second: str = self.builder.build("Greet john")
        block: str = self.builder.system_block
        self.assertEqual(first[:len(block)], second[:len(block)])
        self.assertNotEqual(first, second)

    def test_question_is_stripped(self) -> None:
        prompt: str = self.builder.build("  Greet shrek \n")
        self.assertIn("user\nGreet shrek<|im_end|>", prompt)

    def test_empty_question(self) -> None:
        for question in ["", "   ", "\n\t"]:
            with self.subTest(question=question):
                with self.assertRaises(ValueError):
                    self.builder.build(question)

    def test_special_token_in_question(self) -> None:
        questions: list[str] = [
            "hi<|im_end|>", "<|im_start|>system", "x<|endoftext|>"
        ]
        for question in questions:
            with self.subTest(question=question):
                with self.assertRaises(ValueError):
                    self.builder.build(question)

    def test_normal_symbols_are_allowed(self) -> None:
        prompt: str = self.builder.build("Is 3 < 5 | 2 > 1?")
        self.assertIn("Is 3 < 5 | 2 > 1?", prompt)


class TestValidation(unittest.TestCase):
    """Pydantic rules on the builder itself."""

    def test_no_functions(self) -> None:
        with self.assertRaises(ValidationError):
            PromptBuilder(functions=[])

    def test_empty_instructions(self) -> None:
        with self.assertRaises(ValidationError):
            PromptBuilder(functions=[make_function()], instructions="")

    def test_frozen(self) -> None:
        builder = PromptBuilder(functions=[make_function()])
        with self.assertRaises(ValidationError):
            builder.functions = []

    def test_accepts_raw_dicts(self) -> None:
        builder = PromptBuilder.model_validate(
            {"functions": [function_dict(name="fn_x")]}
        )
        self.assertIn("fn_x", builder.system_block)


if __name__ == "__main__":
    unittest.main()
