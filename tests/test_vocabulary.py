"""Tests for src/tokenization/vocabulary.py (fast, no model needed)."""

import unittest

from pydantic import ValidationError

from src.tokenization.vocabulary import (
    Vocabulary,
    _build_byte_decoder,
    _token_to_text,
)
from tests.helpers import TempDir


class TestByteDecoder(unittest.TestCase):
    """The byte-level BPE table (stored character -> byte)."""

    def setUp(self) -> None:
        self.table: dict[str, int] = _build_byte_decoder()

    def test_covers_all_256_bytes(self) -> None:
        self.assertEqual(len(self.table), 256)
        self.assertEqual(sorted(self.table.values()), list(range(256)))

    def test_known_characters(self) -> None:
        self.assertEqual(self.table["Ġ"], 0x20)  # space
        self.assertEqual(self.table["Ċ"], 0x0A)  # newline
        self.assertEqual(self.table["ĉ"], 0x09)  # tab
        self.assertEqual(self.table["a"], ord("a"))


class TestTokenToText(unittest.TestCase):
    """Converting one vocab.json token into its real text."""

    def test_leading_space(self) -> None:
        self.assertEqual(_token_to_text("Ġsum"), " sum")

    def test_newline(self) -> None:
        self.assertEqual(_token_to_text("Ċ"), "\n")

    def test_multi_byte_character(self) -> None:
        self.assertEqual(_token_to_text("Ã©"), "é")

    def test_partial_character_is_none(self) -> None:
        self.assertIsNone(_token_to_text("Ã"))

    def test_unknown_character_is_none(self) -> None:
        self.assertIsNone(_token_to_text("€"))


class TestVocabulary(unittest.TestCase):
    """Building a Vocabulary from a small fake vocab.json."""

    def setUp(self) -> None:
        self.tmp = TempDir()
        self.path = self.tmp.write_json(
            "vocab.json", {"What": 0, "Ġis": 1, "Ã©": 2, "Ã": 3, "?": 4}
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_from_file(self) -> None:
        vocab = Vocabulary.from_file(self.path, size=10)
        self.assertEqual(vocab.text_of(1), " is")
        self.assertEqual(vocab.text_of(2), "é")

    def test_partial_tokens_are_left_out(self) -> None:
        vocab = Vocabulary.from_file(self.path, size=10)
        self.assertIsNone(vocab.text_of(3))
        self.assertEqual(len(vocab.id_to_text), 4)

    def test_ids_beyond_file_have_no_text(self) -> None:
        vocab = Vocabulary.from_file(self.path, size=10)
        self.assertIsNone(vocab.text_of(9))

    def test_decode_joins_and_skips_missing(self) -> None:
        vocab = Vocabulary.from_file(self.path, size=10)
        self.assertEqual(vocab.decode([0, 1, 3, 4, 9]), "What is?")

    def test_id_out_of_range_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            Vocabulary.from_file(self.path, size=3)

    def test_size_must_be_positive(self) -> None:
        with self.assertRaises(ValidationError):
            Vocabulary(id_to_text={0: "a"}, size=0)

    def test_empty_vocabulary_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            Vocabulary(id_to_text={}, size=5)

    def test_frozen(self) -> None:
        vocab = Vocabulary.from_file(self.path, size=10)
        with self.assertRaises(ValidationError):
            vocab.size = 99

    def test_missing_file(self) -> None:
        with self.assertRaises(ValueError):
            Vocabulary.from_file(self.tmp.path / "nope.json", size=10)

    def test_invalid_json(self) -> None:
        with self.assertRaises(ValueError):
            Vocabulary.from_file(self.tmp.write_text("v.json", "{"), 10)

    def test_not_an_object(self) -> None:
        with self.assertRaises(ValueError):
            Vocabulary.from_file(self.tmp.write_json("v.json", []), 10)

    def test_non_integer_id(self) -> None:
        path = self.tmp.write_json("v.json", {"a": "zero"})
        with self.assertRaises(ValueError):
            Vocabulary.from_file(path, 10)


if __name__ == "__main__":
    unittest.main()
