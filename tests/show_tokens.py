"""Show how a prompt is tokenized and encoded.

Run from the project root:
    uv run python -m tests.show_tokens "What is the sum of 2 and 3?"
    uv run python -m tests.show_tokens                # asks for a prompt
    uv run python -m tests.show_tokens --full "Greet shrek"
    uv run python -m tests.show_tokens --pieces "2 and 3"

For each token it prints:
    id       the number the model sees
    stored   the token as written in vocab.json (Ġ = space, Ċ = newline)
    text     the real text it stands for

Options:
    --full    encode the whole built prompt (system block + question),
              exactly what the model will receive
    --pieces  also encode each word separately, to show why the whole
              string must be encoded at once
"""

import argparse
import os
import sys

from src.loader.json_loader import json_loader
from src.prompt import PromptBuilder
from src.tokenization import EncodedPrompt, PromptEncoder
from tests.helpers import FUNCTIONS_PATH, load_added_tokens, load_raw_vocab


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(
        description="Show the tokens and ids of a prompt."
    )
    parser.add_argument("prompt", nargs="*", help="the text to encode")
    parser.add_argument("--full", action="store_true",
                        help="encode the full built prompt")
    parser.add_argument("--pieces", action="store_true",
                        help="compare with encoding word by word")
    parser.add_argument("--device", default=os.environ.get("CMM_DEVICE",
                                                           "cpu"),
                        help="cpu, cuda or mps (default: cpu)")
    return parser.parse_args()


def print_table(
    encoded: EncodedPrompt,
    id_to_stored: dict[int, str],
    added: dict[int, str],
) -> None:
    """Print one row per token: position, id, stored form, real text."""
    print(f"\n{'#':>4}  {'id':>7}  {'stored (vocab.json)':<24}  text")
    print(f"{'-' * 4}  {'-' * 7}  {'-' * 24}  {'-' * 20}")
    for pos, (token_id, text) in enumerate(
        zip(encoded.input_ids, encoded.tokens)
    ):
        if token_id in added:
            stored, shown = "(special)", added[token_id]
        else:
            stored = id_to_stored.get(token_id, "?")
            shown = repr(text) if text is not None else "(partial byte)"
        print(f"{pos:>4}  {token_id:>7}  {stored:<24}  {shown}")


def print_summary(encoder: PromptEncoder, encoded: EncodedPrompt) -> None:
    """Print the id list, counts and a round-trip check."""
    ids: list[int] = encoded.input_ids
    rebuilt: str = encoder.vocabulary.decode(ids)
    print(f"\ninput_ids ({len(ids)} tokens):\n{ids}")
    print(f"\ncharacters: {len(encoded.text)}   tokens: {len(ids)}   "
          f"chars per token: {len(encoded.text) / len(ids):.2f}")
    if rebuilt == encoded.text:
        print("round trip: ids -> text gives back the exact input")
    else:
        print("round trip: differs (special tokens have no text)")


def print_pieces(encoder: PromptEncoder, text: str) -> None:
    """Encode word by word and compare with the whole-string encoding."""
    whole: list[int] = encoder.encode(text).input_ids
    pieces: list[int] = []
    for word in text.split():
        pieces += encoder.encode(word).input_ids
    print("\n--- whole string vs word by word ---")
    print(f"whole : {whole}")
    print(f"pieces: {pieces}")
    print("same ids" if whole == pieces else
          "DIFFERENT ids: spaces belong to tokens, so always encode the "
          "whole string at once")


def main() -> None:
    """Encode the given prompt and print every step."""
    args: argparse.Namespace = parse_args()
    question: str = " ".join(args.prompt) or input("Prompt: ")

    try:
        print(f"Loading model on {args.device} ...")
        encoder: PromptEncoder = PromptEncoder.load(device=args.device)
        id_to_stored: dict[int, str] = {
            i: s for s, i in load_raw_vocab(
                encoder.model.get_path_to_vocab_file()).items()
        }
        added: dict[int, str] = load_added_tokens(
            encoder.model.get_path_to_tokenizer_file()
        )
        text: str = question
        if args.full:
            builder = PromptBuilder(functions=json_loader(FUNCTIONS_PATH))
            text = builder.build(question)
        encoded: EncodedPrompt = encoder.encode(text)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"\nText to encode:\n{text!r}")
    print_table(encoded, id_to_stored, added)
    print_summary(encoder, encoded)
    if args.pieces:
        print_pieces(encoder, question)


if __name__ == "__main__":
    main()
