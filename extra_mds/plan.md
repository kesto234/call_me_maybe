# Plan — what to build next

Already done: JSON loaders (`src/loader/`), tokenization
(`src/tokenization/`, see `documentation.md`), the prompt builder
(`src/prompt/`) and the tests (`tests/`). Everything that exists so far is
summarised in **Project inventory** at the end of this file.

The next big part is the **constrained decoder**: the generation loop that
uses `PromptEncoder` and `Vocabulary`, and the core of the project. Two small
pieces come first, because the decoder needs them.

---

## 1. Move the loaders into `src/` (about 15 minutes)

- [x] Move `json_loader.py` and `prompt_loader.py` into something like
      `src/loaders/`, next to `tokenization/`. (Done: `src/loader/`.)

Then everything imports from one package and `python -m src` can find it.

---

## 2. Prompt builder (small, and the next real step)

Right now the encoder has nothing useful to encode. The model has to see the
functions and the question together.

- [x] Write a `PromptBuilder` (pydantic) class that takes
      `list[FunctionDefinition]` and one question and returns the full string.
- [x] Use Qwen's `<|im_start|>` chat format; a 0.6B model picks the right
      function much more often with it.
- [x] Write the function list once in the builder, not separately for each
      question.

---

## 3. Constrained decoder (the core)

Build it in stages, testing each one before starting the next.

### a. Plain greedy loop, no constraints
- [ ] Logits → argmax → append → repeat, with a maximum token count.

This confirms the loop runs and shows what the model "wants" to say.

### b. Choosing the function name
- [ ] Write `{"name": "` yourself.
- [ ] At each step, only allow tokens whose text keeps the output a prefix of
      one of the names in `functions_definition.json`.
- [ ] Stop when exactly one full name matches.

This is the easiest constraint and teaches you the masking pattern.

### c. Parameter values by type
Once you know the function, its `parameters` tell you the keys and types.
You write `", "parameters": {"a": ` yourself, and the model only fills in the
values.

- [ ] `number` / `integer`: digits, `.`, `-` and nothing else, until the
      token that ends the value.
- [ ] `string`: any text until the closing `"`. Watch out for tokens that
      contain a `"` followed by more text.
- [ ] `boolean`: only prefixes of `true` / `false`.

### d. Building the result
- [ ] Turn what you generated into a validated pydantic object
      (`FunctionCall`: `prompt`, `name`, `parameters`).
- [ ] Convert `number` values to `float`: the subject's example output writes
      `{"a": 2.0, "b": 3.0}`.

---

## 4. CLI and output writer

- [ ] `src/__main__.py` reads `--functions_definition`, `--input` and
      `--output`.
- [ ] Write `data/output/function_calls.json`.
- [ ] Catch every error so the program never shows a raw traceback.

This comes last because it's only connecting finished parts.

---

## Why this order

- Each step can be tested on its own, and each one uses only what's already
  built.
- Step 3b is where you learn whether your masking approach works. If
  something there is unclear, it's better to find out before writing the
  string and number logic.
- The subject warns that the input files may change during peer review, so
  nothing in the decoder can be hard-coded. Function names, keys and types
  must all come from `functions_definition.json`.

---

## Output rules (from the subject)

Each object in `function_calls.json` has exactly these keys:

- `prompt` (string): the original request
- `name` (string): the function to call
- `parameters` (object): all required arguments, with the correct types

The file must be valid JSON. Keys and types must match
`functions_definition.json` exactly, and no extra keys or prose are allowed.

---

# Project inventory

Everything that exists in the project so far: what each file does, which
libraries it uses, and why it is built that way.

## Overview

```
call_me_maybe/
├── pyproject.toml              project config: dependencies, uv workspace, mypy
├── llm_sdk/                    provided SDK (Small_LLM_Model), unchanged
├── src/
│   ├── __init__.py             makes src a package (for `python -m src`)
│   ├── loader/                 JSON input files → validated pydantic objects
│   │   ├── json_loader.py
│   │   └── prompt_loader.py
│   ├── tokenization/           text → token ids, token ids → text
│   │   ├── vocabulary.py
│   │   └── encoder.py
│   └── prompt/                 functions + question → full prompt string
│       └── builder.py
├── tests/                      unit tests + exploration scripts (not submitted)
└── extra_mds/                  notes: documentation.md, plan.md
```

How the parts connect:

```
loader ──► list[FunctionDefinition] ──► prompt.PromptBuilder ──► str
loader ──► list[PromptSpec] ─────────────────┘                    │
                                                                  ▼
                              tokenization.PromptEncoder ──► EncodedPrompt
                              tokenization.Vocabulary   ──► (used by the decoder next)
```

Each package does one job and only depends on the ones before it:
`loader` depends on nothing, `prompt` on `loader`, `tokenization` on
`llm_sdk` only. Nothing imports "upwards", so each part can be tested alone.

---

## `src/loader/`: reading the input files

### `json_loader.py`

**What it does:** reads `functions_definition.json` and returns
`list[FunctionDefinition]`.

| Class / function | Role |
|---|---|
| `ParamSpec` | one parameter's type (`"type": "number"` → `param_type`) |
| `ReturnSpec` | the return type (`"returns": {"type": ...}` → `return_type`) |
| `FunctionDefinition` | `name`, `description`, `parameters: dict[str, ParamSpec]`, `returns` |
| `json_loader(path)` | open → parse → check it's a non-empty list → validate each entry |

**Libraries:**

| Library | Used for |
|---|---|
| `json` (stdlib) | parsing the file |
| `pathlib.Path` (stdlib) | path handling (`expanduser`) |
| `typing.Literal` (stdlib) | `JsonType = Literal["number", "integer", "string", "boolean"]` |
| `typing.Any` (stdlib) | the type of raw parsed JSON before validation |
| **pydantic** | `BaseModel`, `Field(alias="type")`, `ConfigDict(extra="forbid")`, `field_validator`, `ValidationError` |

**Why this approach:**

- **Typed objects, not raw dicts.** mypy can check `fn.parameters["a"].param_type`;
  it can't check `d["parameters"]["a"]["type"]`. The subject also requires
  pydantic for every class. Plain dicts are still one call away:
  `fn.model_dump(by_alias=True)`.
- **`alias="type"`.** The JSON key is `type`, but `type` is a Python
  built-in, so the field is named `param_type` and mapped to the key.
- **`Literal` types.** A typo like `"numbr"` or an unsupported `"float"` is
  rejected when loading, not discovered later in the decoder.
- **`extra="forbid"`.** A misspelled key (`"paramters"`) raises an error
  instead of being dropped silently. Silently dropped data caused the
  original `returns` bug.
- **The name validator returns the value.** A `field_validator` that
  doesn't return stores `None`; that was the original "names are `None`" bug.
- **Every failure becomes one `ValueError`** with the file and the index of
  the bad entry, and `from None` hides the internal traceback. The subject
  says the program must never crash with a raw error.
- **Not a list → error before empty → error**, so `{}` is reported as the
  wrong shape, not as "empty".

> ⚠ Still contains an old copy of `PromptSpec` / `prompt_loader` and a test
> `main()` below `json_loader()`. Delete them: the real ones live in
> `prompt_loader.py`, and the old copy fails `mypy .`.

### `prompt_loader.py`

**What it does:** reads `function_calling_tests.json` and returns
`list[PromptSpec]` (`PromptSpec.prompt: str`).

**Libraries:** `json`, `pathlib`, `typing.Any`; **pydantic** (`BaseModel`,
`ConfigDict`, `Field`, `ValidationError`).

**Why this approach:** the same structure and error handling as
`json_loader`, so both files fail in the same, predictable way. The two
loaders are kept separate because they read different files with different
schemas, and the encoder doesn't depend on either.

### `__init__.py`

Marks `loader` as a regular package. Needed for mypy (configured with
`namespace_packages = false`) and for imports like
`from src.loader.json_loader import FunctionDefinition`.

---

## `src/tokenization/`: text ↔ token ids

Split into two modules because the jobs differ: `vocabulary.py` is pure
data (no model needed, reused by the decoder), and `encoder.py` depends on
the model. `__init__.py` re-exports `Vocabulary`, `EncodedPrompt` and
`PromptEncoder`, so callers don't need to know which file holds what.

### `vocabulary.py`

**What it does:** builds the **id → text** lookup from the model's
`vocab.json`, decoding the byte-level BPE form (`Ġsum` → `" sum"`,
`Ã©` → `"é"`).

| Class / function | Role |
|---|---|
| `_build_byte_decoder()` | GPT-2's 256-entry table (stored char → byte), reversed |
| `_token_to_text(token)` | one stored token → real text, or `None` for half a character |
| `Vocabulary` | `id_to_text: dict[int, str]`, `size: int` (number of logits) |
| `Vocabulary.from_file(path, size)` | build and validate from `vocab.json` |
| `text_of(id)` / `decode(ids)` | look up one token / join several |

**Libraries:** `json`, `pathlib`; **pydantic** (`BaseModel`, `ConfigDict`,
`Field(gt=0)`, `model_validator`).

**Why this approach:**

- **The full byte table, not just `Ġ`/`Ċ` replacement.** Replacing two
  characters breaks every non-ASCII token. The table is the inverse of how
  the vocabulary was built, so it's exact.
- **Partial tokens are left out** (1,448 of them). Half a UTF-8 character
  can never be valid inside the JSON output, so the decoder shouldn't see it.
- **`size` comes from the model's logits (151,936), not from the file
  (151,643).** Ids without text are special tokens; the decoder must know
  they exist so it can mask them.
- **Built once at startup.** The decoder will look up thousands of ids per
  generated token; a dict lookup is the fastest option.
- **`frozen=True` + a validator** that all ids fit in `[0, size)`. This
  catches loading the vocab of a different model.

### `encoder.py`

**What it does:** wraps `Small_LLM_Model` and turns strings into
`EncodedPrompt` objects.

| Class | Role |
|---|---|
| `EncodedPrompt` | `text`, `input_ids: list[int]`, `tokens: list[str \| None]` |
| `PromptEncoder` | holds the `model` and its `vocabulary` |
| `PromptEncoder.load(device)` | load the model, measure the logits size, build the vocabulary |
| `encode(text)` / `encode_all(texts)` | encode one / several strings, each one whole |

**Libraries:** `collections.abc.Iterable` (stdlib); **pydantic**
(`BaseModel`, `ConfigDict(arbitrary_types_allowed=True)`, `Field`,
`model_validator`); **llm_sdk** (`Small_LLM_Model`).

**Why this approach:**

- **The SDK's `encode()`, no custom BPE.** The model only understands ids
  from its own tokenizer. `encode()` does tokenizing and encoding in one call.
- **Whole strings only.** `"2 and 3"` encoded at once gives different ids
  than word by word (`" and"` 323 vs `"and"` 437).
- **`.tolist()` on the returned tensor**, so no `import torch`. The subject
  forbids using torch directly.
- **Token texts come from `Vocabulary`, not the SDK's tokenizer.**
  `model._tokenizer` is private, and the subject forbids private SDK members.
- **`arbitrary_types_allowed=True`** lets a pydantic model hold the SDK
  class (checked with `isinstance`), so `PromptEncoder` still follows the
  "all classes use pydantic" rule.
- **`load()` turns every loading failure into one `RuntimeError`** (no
  network, GPU without `accelerate`, missing files), so the program can show
  a clear message.
- **No dependency on the loaders.** `encode_all` takes plain strings.

---

## `src/prompt/`: building the model's input

### `builder.py`

**What it does:** turns `list[FunctionDefinition]` + one question into the
full prompt string, in Qwen's chat format (162 tokens for the current files).

| Member | Role |
|---|---|
| `IM_START`, `IM_END`, `EMPTY_THINK` | the chat markers, named once |
| `PromptBuilder.functions` / `.instructions` | inputs (`min_length=1`) |
| `model_post_init` → `_system_block` | the fixed part, built once |
| `_format_function(fn)` | `- fn_add_numbers(a: number, b: number) -> number: Add …` |
| `build(question)` | system block + user turn + assistant start |

**Libraries:** `re` (stdlib, to detect `<|…|>` markers), `typing.Any`;
**pydantic** (`BaseModel`, `ConfigDict(frozen=True)`, `Field`,
`PrivateAttr`); `..loader.json_loader.FunctionDefinition`.

**Why this approach:**

- **It only builds text.** It doesn't touch the model or tokens, so the
  prompt wording can change without touching the decoder.
- **The builder stops where the answer begins.** Everything after
  `<|im_start|>assistant\n<think>\n\n</think>\n\n` belongs to the decoder.
- **Chat format.** It's what Qwen was trained on, so the model reads the
  roles correctly. The special-token boundaries also make the system block's
  ids a stable prefix (tested).
- **Compact one-line functions instead of raw JSON.** About a third of the
  tokens. The SDK re-runs the model over the whole prompt for every
  generated token, so a shorter prompt speeds up everything.
- **The system block is built once** (`PrivateAttr` set in
  `model_post_init`); `build()` only adds the question.
- **Nothing hard-coded.** Names, parameters and descriptions all come from
  the loaded definitions, since reviewers may swap the input files.
- **Questions with `<|im_end|>` etc. are rejected**, because the tokenizer
  would read them as real markers and break the structure.
- **The empty `<think>` block** puts Qwen3 in its non-thinking mode, so it
  answers directly.

---

## `tests/`: unit tests and exploration scripts (not submitted)

Run from the project root (`-m` is needed so `src` can be imported):

```bash
uv run python -m unittest discover -s tests -t . -v
```

| File | What it is | Needs the model |
|---|---|---|
| `__init__.py` | makes `tests` a package; explains how to run | — |
| `helpers.py` | `TempDir` (temporary input files), `function_dict`, `load_raw_vocab`, `load_added_tokens`, data paths | — |
| `test_loaders.py` | 22 tests: real files + every kind of bad input | no |
| `test_vocabulary.py` | 19 tests: byte table, token decoding, a fake 5-token vocab | no |
| `test_prompt_builder.py` | 17 tests: line format, layout, edge cases, pydantic rules | no |
| `test_encoder.py` | 13 tests: real ids, whole vs pieces, round trip, the built prompt | yes |
| `show_tokens.py` | script: table of id / stored token / text for any prompt (`--full`, `--pieces`) | yes |
| `show_vocab.py` | script: explore `vocab.json` (`--search`, `--id`, `--token`, `--special`, `--export`) | yes |

**Libraries:**

| Library | Used for |
|---|---|
| `unittest` (stdlib) | the test framework: `TestCase`, assertions, `setUp`/`setUpClass`, `subTest`, `SkipTest` |
| `tempfile` (stdlib) | throwaway folders for bad input files |
| `argparse` (stdlib) | command-line options of the two scripts |
| `os`, `sys` (stdlib) | `CMM_DEVICE` environment variable, error output and exit codes |
| **pydantic** | `ValidationError`, to check the class rules |
| **llm_sdk** | the model, in `test_encoder.py` and `show_vocab.py` |

**Why this approach:**

- **`unittest` rather than `pytest`.** The subject allows either; `unittest`
  is in the standard library, so no extra dependency.
- **Temporary files** for bad input, so `data/` is never touched.
- **A fake vocab** for `test_vocabulary.py`, so the logic is tested in
  milliseconds without the 151k-token file.
- **`setUpClass`** loads the model once per class; **`SkipTest`** skips the
  model tests (instead of failing them) when the model can't load.
- **The scripts have no `test_` prefix**, so `discover` doesn't run them.
- **Special-token names come from `tokenizer.json`**
  (`get_path_to_tokenizer_file()`), because the SDK's `decode()` deletes them.

---

## Project configuration

### `pyproject.toml`

| Setting | Why |
|---|---|
| `llm-sdk` as an editable **uv workspace** dependency | `uv sync` installs the SDK, so `from llm_sdk import Small_LLM_Model` works. Without it Python found the outer `llm_sdk/` folder (no `__init__.py`) instead. |
| `[tool.mypy] namespace_packages = false` | stops mypy from treating that outer folder as the package |
| mypy override `ignore_missing_imports` for `llm_sdk` | the SDK ships no type information (`py.typed`) |

**Tools:** **uv** (dependencies, virtual env, `uv run`), **mypy** and
**flake8** (run with `uv run --with mypy …` / `uv run --with flake8 …`,
using the subject's lint flags). All new code passes both.

---

## Libraries at a glance

| Library | Kind | Where | Allowed by the subject? |
|---|---|---|---|
| `json`, `pathlib`, `typing`, `re`, `collections.abc` | stdlib | `src/` | yes |
| `unittest`, `tempfile`, `argparse`, `os`, `sys` | stdlib | `tests/` | yes (tests aren't submitted) |
| **pydantic** | third-party | every class in `src/` | yes, required for all classes |
| **llm_sdk** | provided | `encoder.py`, tests | yes, public methods only |
| `torch`, `transformers`, `huggingface_hub` | third-party | **only inside `llm_sdk`** | not imported by our code (forbidden) |
| `numpy` | third-party | not used yet | yes, likely useful for masking logits |

---

## Leftovers to clean up

- [ ] `src/loader/json_loader.py`: delete the old `PromptSpec`,
      `prompt_loader` and test `main()` below `json_loader()`.
- [ ] `main.py` (project root): imports `from json_loader …`, which no
      longer exists. Delete it; `src/__main__.py` replaces it in step 4.
- [ ] `src/call_me_maybe/`: leftover from the uv template, unused by
      `python -m src`.
- [ ] GPU: `PromptEncoder.load()` needs `uv add accelerate` on a CUDA
      machine, or `device="cpu"`.
- [ ] Decide whether `tests/` goes in `.gitignore` (the subject says tests
      are not submitted).
