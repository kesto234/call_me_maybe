"""Explore the model's vocab.json (token string -> id).

Run from the project root:
    uv run python -m tests.show_vocab                    # overview + first 30
    uv run python -m tests.show_vocab --range 15 25      # ids 15..25
    uv run python -m tests.show_vocab --id 2629 220      # look up ids
    uv run python -m tests.show_vocab --token Ġsum       # stored token
    uv run python -m tests.show_vocab --search " sum"    # find by real text
    uv run python -m tests.show_vocab --special          # the 26 special ids
    uv run python -m tests.show_vocab --export vocab_readable.tsv

vocab.json is one single 2.8 MB line, so --export writes a readable
copy: one token per line, sorted by id, as  id <TAB> stored <TAB> text.
Special tokens are not in vocab.json; they come from tokenizer.json.
"""

import argparse
import os
import sys
from pathlib import Path

from llm_sdk import Small_LLM_Model

from src.tokenization.vocabulary import _token_to_text
from tests.helpers import load_added_tokens, load_raw_vocab


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Explore vocab.json.")
    parser.add_argument("--range", nargs=2, type=int,
                        metavar=("START", "END"),
                        help="show ids START..END (inclusive)")
    parser.add_argument("--id", nargs="+", type=int, metavar="ID",
                        help="look up one or more ids")
    parser.add_argument("--token", nargs="+", metavar="STORED",
                        help="look up tokens as written in vocab.json")
    parser.add_argument("--search", metavar="TEXT",
                        help="find tokens whose real text contains TEXT")
    parser.add_argument("--special", action="store_true",
                        help="list the special tokens")
    parser.add_argument("--export", metavar="FILE",
                        help="write the whole vocabulary to a TSV file")
    parser.add_argument("--limit", type=int, default=30,
                        help="max rows to print (default 30)")
    parser.add_argument("--device", default=os.environ.get("CMM_DEVICE",
                                                           "cpu"),
                        help="cpu, cuda or mps (default: cpu)")
    return parser.parse_args()


def shown_text(stored: str) -> str:
    """The real text of a stored token, printed with quotes."""
    text: str | None = _token_to_text(stored)
    return repr(text) if text is not None else "(partial byte)"


def print_rows(rows: list[tuple[int, str, str]], limit: int) -> None:
    """Print (id, stored, text) rows, at most `limit` of them."""
    print(f"\n{'id':>7}  {'stored (vocab.json)':<24}  text")
    print(f"{'-' * 7}  {'-' * 24}  {'-' * 20}")
    for token_id, stored, text in rows[:limit]:
        print(f"{token_id:>7}  {stored:<24}  {text}")
    if len(rows) > limit:
        print(f"... {len(rows) - limit} more (use --limit)")


def print_overview(raw: dict[str, int], added: dict[int, str],
                   vocab_path: str) -> None:
    """Print where the file is and what it contains."""
    partial: int = sum(1 for s in raw if _token_to_text(s) is None)
    print(f"\nvocab.json : {vocab_path}")
    print(f"entries    : {len(raw)}  (ids {min(raw.values())}"
          f"..{max(raw.values())})")
    print(f"partial    : {partial} tokens are only part of a character")
    print(f"special    : {len(added)} more ids "
          f"({min(added)}..{max(added)}) live in tokenizer.json")
    print("format     : {\"token string\": id, ...}  "
          "Ġ = space, Ċ = newline")


def export(path: Path, by_id: dict[int, str], added: dict[int, str]) -> None:
    """Write every token, sorted by id, as a tab-separated file."""
    with open(path, "w", encoding="utf-8") as file:
        file.write("id\tstored\ttext\n")
        for token_id in sorted(set(by_id) | set(added)):
            if token_id in added:
                file.write(f"{token_id}\t(special)\t{added[token_id]}\n")
            else:
                stored: str = by_id[token_id]
                file.write(f"{token_id}\t{stored}\t{shown_text(stored)}\n")
    print(f"\nwrote {len(by_id) + len(added)} rows to {path}")


def main() -> None:
    """Load vocab.json through the SDK and show what was asked for."""
    args: argparse.Namespace = parse_args()
    try:
        print(f"Loading model on {args.device} ...")
        model = Small_LLM_Model(device=args.device)
        vocab_path: str = model.get_path_to_vocab_file()
        raw: dict[str, int] = load_raw_vocab(vocab_path)
        added: dict[int, str] = load_added_tokens(
            model.get_path_to_tokenizer_file()
        )
    except Exception as error:
        print(f"Error: could not load the vocabulary: {error}",
              file=sys.stderr)
        sys.exit(1)

    by_id: dict[int, str] = {i: s for s, i in raw.items()}

    def row(token_id: int) -> tuple[int, str, str]:
        if token_id in added:
            return token_id, "(special)", added[token_id]
        if token_id in by_id:
            return token_id, by_id[token_id], shown_text(by_id[token_id])
        return token_id, "(no such id)", ""

    rows: list[tuple[int, str, str]]
    if args.range:
        start, end = args.range
        rows = [row(i) for i in range(start, end + 1)]
    elif args.id:
        rows = [row(i) for i in args.id]
    elif args.token:
        rows = [(raw[s], s, shown_text(s)) if s in raw
                else (-1, s, "(not in vocab.json)") for s in args.token]
    elif args.search is not None:
        rows = sorted(
            (i, s, shown_text(s)) for s, i in raw.items()
            if args.search in (_token_to_text(s) or "")
        )
        print(f"\n{len(rows)} tokens contain {args.search!r}")
    elif args.special:
        rows = [row(i) for i in sorted(added)]
    elif args.export:
        try:
            export(Path(args.export), by_id, added)
        except OSError as error:
            print(f"Error: cannot write {args.export}: {error.strerror}",
                  file=sys.stderr)
            sys.exit(1)
        return
    else:
        print_overview(raw, added, vocab_path)
        rows = [row(i) for i in range(args.limit)]
    print_rows(rows, args.limit)


if __name__ == "__main__":
    main()
