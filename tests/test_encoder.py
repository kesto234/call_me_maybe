"""Tests for src/tokenization/encoder.py with the real model (slow).

Loads Qwen3-0.6B once for the whole file. Uses the CPU unless the
CMM_DEVICE environment variable says otherwise.
"""

import os
import unittest

from pydantic import ValidationError

from src.loader.json_loader import json_loader
from src.loader.prompt_loader import prompt_loader
from src.prompt import PromptBuilder
from src.tokenization import EncodedPrompt, PromptEncoder
from tests.helpers import FUNCTIONS_PATH, PROMPTS_PATH

DEVICE: str = os.environ.get("CMM_DEVICE", "cpu")


class TestPromptEncoder(unittest.TestCase):
    """PromptEncoder and the Vocabulary it builds."""

    encoder: PromptEncoder

    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.encoder = PromptEncoder.load(device=DEVICE)
        except RuntimeError as error:
            raise unittest.SkipTest(f"model not available: {error}")

    def test_vocabulary_sizes(self) -> None:
        vocab = self.encoder.vocabulary
        self.assertEqual(vocab.size, 151936)
        self.assertGreater(len(vocab.id_to_text), 150000)

    def test_known_encoding(self) -> None:
        enc: EncodedPrompt = self.encoder.encode("What is the sum of 2 and 3?")
        self.assertEqual(
            enc.input_ids,
            [3838, 374, 279, 2629, 315, 220, 17, 323, 220, 18, 30],
        )
        self.assertEqual(
            enc.tokens,
            ["What", " is", " the", " sum", " of", " ",
             "2", " and", " ", "3", "?"],
        )

    def test_one_token_text_per_id(self) -> None:
        enc = self.encoder.encode("Reverse the string 'hello'")
        self.assertEqual(len(enc.tokens), len(enc.input_ids))

    def test_whole_differs_from_pieces(self) -> None:
        whole: list[int] = self.encoder.encode("2 and 3").input_ids
        pieces: list[int] = []
        for part in ["2", "and", "3"]:
            pieces += self.encoder.encode(part).input_ids
        self.assertNotEqual(whole, pieces)

    def test_round_trip(self) -> None:
        for text in ["Reverse 'hello' 1.5", "café\nnaïve", "Greet shrek"]:
            with self.subTest(text=text):
                ids = self.encoder.encode(text).input_ids
                self.assertEqual(self.encoder.vocabulary.decode(ids), text)

    def test_digits_are_single_tokens(self) -> None:
        enc = self.encoder.encode("265")
        self.assertEqual(enc.tokens, ["2", "6", "5"])

    def test_special_token_has_no_text(self) -> None:
        enc = self.encoder.encode("<|im_start|>user")
        self.assertEqual(enc.input_ids[0], 151644)
        self.assertIsNone(enc.tokens[0])

    def test_empty_text(self) -> None:
        with self.assertRaises(ValueError):
            self.encoder.encode("")

    def test_encode_all_real_prompts(self) -> None:
        prompts = prompt_loader(PROMPTS_PATH)
        encoded = self.encoder.encode_all(p.prompt for p in prompts)
        self.assertEqual(len(encoded), len(prompts))
        self.assertEqual([e.text for e in encoded],
                         [p.prompt for p in prompts])

    def test_frozen(self) -> None:
        enc = self.encoder.encode("hi")
        with self.assertRaises(ValidationError):
            enc.input_ids = [1]


class TestBuiltPromptEncoding(unittest.TestCase):
    """The prompt builder's output, run through the real tokenizer."""

    encoder: PromptEncoder
    builder: PromptBuilder

    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.encoder = PromptEncoder.load(device=DEVICE)
        except RuntimeError as error:
            raise unittest.SkipTest(f"model not available: {error}")
        cls.builder = PromptBuilder(functions=json_loader(FUNCTIONS_PATH))

    def test_chat_markers_are_special_tokens(self) -> None:
        enc = self.encoder.encode(self.builder.build("Greet shrek"))
        special: list[int] = [i for i, t in zip(enc.input_ids, enc.tokens)
                              if t is None]
        # 3 x <|im_start|>, 3 x <|im_end|>, <think>, </think>
        self.assertEqual(special.count(151644), 3)
        self.assertEqual(special.count(151645), 2)

    def test_prompt_length_is_reasonable(self) -> None:
        enc = self.encoder.encode(self.builder.build("Greet shrek"))
        print(f"\n    built prompt = {len(enc.input_ids)} tokens")
        self.assertLess(len(enc.input_ids), 300)

    def test_system_block_ids_are_a_stable_prefix(self) -> None:
        block_ids = self.encoder.encode(self.builder.system_block).input_ids
        full_text: str = self.builder.build("Greet john")
        full_ids = self.encoder.encode(full_text).input_ids
        self.assertEqual(full_ids[:len(block_ids)], block_ids)


if __name__ == "__main__":
    unittest.main()
