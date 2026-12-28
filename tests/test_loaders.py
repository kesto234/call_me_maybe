"""Tests for src/loader: json_loader and prompt_loader."""

import unittest

from src.loader.json_loader import FunctionDefinition, json_loader
from src.loader.prompt_loader import PromptSpec, prompt_loader
from tests.helpers import FUNCTIONS_PATH, PROMPTS_PATH, TempDir, function_dict


class TestJsonLoaderRealFile(unittest.TestCase):
    """json_loader on data/input/functions_definition.json."""

    def setUp(self) -> None:
        self.defs: list[FunctionDefinition] = json_loader(FUNCTIONS_PATH)

    def test_loads_all_functions(self) -> None:
        self.assertEqual(len(self.defs), 5)
        self.assertTrue(all(isinstance(d, FunctionDefinition)
                            for d in self.defs))

    def test_names_are_not_none(self) -> None:
        names: list[str] = [d.name for d in self.defs]
        self.assertEqual(names[0], "fn_add_numbers")
        self.assertTrue(all(n.startswith("fn_") for n in names))

    def test_parameters_and_returns_are_typed(self) -> None:
        add: FunctionDefinition = self.defs[0]
        self.assertEqual(add.parameters["a"].param_type, "number")
        self.assertEqual(add.returns.return_type, "number")

    def test_parameter_order_is_kept(self) -> None:
        regex_fn: FunctionDefinition = self.defs[4]
        self.assertEqual(list(regex_fn.parameters),
                         ["source_string", "regex", "replacement"])

    def test_dump_gives_original_json_shape(self) -> None:
        dumped = self.defs[0].model_dump(by_alias=True)
        self.assertEqual(dumped["parameters"]["a"], {"type": "number"})
        self.assertEqual(dumped["returns"], {"type": "number"})


class TestJsonLoaderErrors(unittest.TestCase):
    """json_loader must raise ValueError (never crash) on bad input."""

    def setUp(self) -> None:
        self.tmp = TempDir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def assert_rejected(self, path: object, fragment: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            json_loader(str(path))
        self.assertIn(fragment, str(ctx.exception))

    def test_missing_file(self) -> None:
        self.assert_rejected(self.tmp.path / "nope.json", "doesn't exist")

    def test_invalid_json(self) -> None:
        self.assert_rejected(self.tmp.write_text("f.json", "[{,]"),
                             "invalid JSON")

    def test_invalid_utf8(self) -> None:
        self.assert_rejected(self.tmp.write_bytes("f.json", b"[\xff]"),
                             "utf-8")

    def test_top_level_not_a_list(self) -> None:
        self.assert_rejected(self.tmp.write_json("f.json", {}), "JSON list")

    def test_empty_list(self) -> None:
        self.assert_rejected(self.tmp.write_json("f.json", []), "empty")

    def test_blank_name(self) -> None:
        bad = function_dict(name="   ")
        self.assert_rejected(self.tmp.write_json("f.json", [bad]),
                             "cannot be empty")

    def test_unknown_type(self) -> None:
        bad = function_dict(parameters={"a": "float"})
        self.assert_rejected(self.tmp.write_json("f.json", [bad]), "index 0")

    def test_missing_returns(self) -> None:
        bad = function_dict()
        del bad["returns"]
        self.assert_rejected(self.tmp.write_json("f.json", [bad]), "returns")

    def test_extra_key(self) -> None:
        bad = function_dict()
        bad["paramters"] = {}
        self.assert_rejected(self.tmp.write_json("f.json", [bad]),
                             "paramters")

    def test_error_names_the_bad_index(self) -> None:
        data = [function_dict(), function_dict(name="")]
        self.assert_rejected(self.tmp.write_json("f.json", data), "index 1")


class TestPromptLoader(unittest.TestCase):
    """prompt_loader on the real file and on bad input."""

    def setUp(self) -> None:
        self.tmp = TempDir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_real_file(self) -> None:
        prompts: list[PromptSpec] = prompt_loader(PROMPTS_PATH)
        self.assertEqual(len(prompts), 11)
        self.assertEqual(prompts[0].prompt, "What is the sum of 2 and 3?")

    def test_missing_file(self) -> None:
        with self.assertRaises(ValueError):
            prompt_loader(str(self.tmp.path / "nope.json"))

    def test_not_a_list(self) -> None:
        with self.assertRaises(ValueError):
            prompt_loader(self.tmp.write_json("p.json", {"prompt": "x"}))

    def test_empty_list(self) -> None:
        with self.assertRaises(ValueError):
            prompt_loader(self.tmp.write_json("p.json", []))

    def test_missing_prompt_key(self) -> None:
        with self.assertRaises(ValueError):
            prompt_loader(self.tmp.write_json("p.json", [{"text": "x"}]))

    def test_extra_key(self) -> None:
        data = [{"prompt": "x", "extra": 1}]
        with self.assertRaises(ValueError):
            prompt_loader(self.tmp.write_json("p.json", data))

    def test_prompt_not_a_string(self) -> None:
        with self.assertRaises(ValueError):
            prompt_loader(self.tmp.write_json("p.json", [{"prompt": 5}]))


if __name__ == "__main__":
    unittest.main()
