# Tokenization and Encoding — Notes

Theory and design decisions behind `src/tokenization/`, the part of
call me maybe that turns prompt text into token ids and token ids back into text.

The facts and numbers here were measured with the SDK's default model,
**Qwen/Qwen3-0.6B**, on the project's own input files.

---

## 1. Where this fits in the pipeline

```
functions_definition.json ─┐
                           ├─► build full prompt string
function_calling_tests.json┘        │
                                    ▼
                         PromptEncoder.encode()          ◄── this part
                                    │  input_ids: list[int]
                                    ▼
              ┌──── get_logits_from_input_ids(input_ids)
              │                     │  151,936 logits
              │                     ▼
              │       mask invalid tokens (-inf)          ◄── uses Vocabulary
              │                     │
              │                     ▼
              │       next_id = argmax(logits)
              │                     │
              └──── input_ids.append(next_id)
                                    │  (stop when the JSON is complete)
                                    ▼
                         json.loads → function_calls.json
```

Encoding happens **once per prompt**, before generation starts. The
`Vocabulary` (id → text) is used on **every generation step**, to decide
which tokens are allowed next.

---

## 2. What a tokenizer does

A language model does not read characters or words. It reads a sequence of
integers (**token ids**), and each id stands for a piece of text (a
**token**) from a fixed vocabulary.

Turning text into ids has two steps:

1. **Tokenization**: split the text into tokens.
   `"What is the sum of 2 and 3?"` → `['What', ' is', ' the', ' sum', ' of', ' ', '2', ' and', ' ', '3', '?']`
2. **Encoding**: replace each token with its id.
   → `[3838, 374, 279, 2629, 315, 220, 17, 323, 220, 18, 30]`

`Small_LLM_Model.encode(text)` does **both steps in one call**.

The reverse mapping goes from ids back to text. For constrained decoding it
matters more than encoding.

---

## 3. Byte-Pair Encoding (BPE)

### 3.1 The idea

BPE builds a vocabulary of subword pieces from training text:

1. Start with single characters (or single bytes) as the vocabulary.
2. Count every adjacent pair of symbols in the training text.
3. Merge the most frequent pair into a new symbol and add it to the vocabulary.
4. Repeat until the vocabulary reaches the target size (about 150k here).

The merges are saved in order (`merges.txt`). To tokenize new text, the
tokenizer applies the same merges in the same order.

### 3.2 What this means in practice

- **Common words become one token**: `' sum'`, `' the'`, `'Reverse'`.
- **Rare words get split** into known pieces:
  `"Greet shrek"` → `['G', 'reet', ' sh', 'rek']`.
- **Leading spaces belong to the word after them**: `' is'` (id 374) and
  `'is'` (id 285) are different tokens.
- **Qwen splits numbers into single digits**: `"265"` → `['2', '6', '5']`, and
  the space before a number is its own token `' '` (id 220). This makes the
  number constraint simple later: only allow `0-9`, `.`, `-`.

### 3.3 Byte-level BPE

Qwen (like GPT-2) runs BPE on **bytes**, not characters. Any text can be
encoded, since every string is a sequence of bytes, so there is never an
"unknown token".

To keep `vocab.json` readable, each of the 256 byte values is stored as a
**printable character**:

| Byte | Meaning | Stored as |
|---|---|---|
| `0x20` | space | `Ġ` |
| `0x0A` | newline | `Ċ` |
| `0x09` | tab | `ĉ` |
| `0xC3 0xA9` | UTF-8 for `é` | `Ã©` |
| printable ASCII (`!`–`~`) | itself | itself |

So `vocab.json` contains `"Ġsum": 2629`, not `" sum": 2629`.

**Replacing only `Ġ` and `Ċ` is not enough.** Every non-ASCII token
(`é`, `ï`, emoji, etc.) would come out as garbage. You need the full
256-entry table (GPT-2's `bytes_to_unicode`) in reverse:

1. Map each stored character to its byte.
2. Join the bytes.
3. Decode as UTF-8.

`_build_byte_decoder()` in `vocabulary.py` builds that table.

**Partial tokens.** Some tokens hold only *part* of a multi-byte UTF-8
character. They cannot be decoded alone (`UnicodeDecodeError`), so they are
left out of the vocabulary: 150,195 of 151,643 tokens have usable text. That's
fine here, because you never want to generate half a character inside JSON.

---

## 4. Rules for using the tokenizer correctly

### 4.1 Always encode the whole string at once

BPE depends on context. Encoding pieces separately and joining the results
gives **different ids** from encoding the whole string:

```
encode("2 and 3")                       → [17, 323, 220, 18]
encode("2") + encode("and") + encode("3") → [17, 437, 18]
```

`"and"` (437) is not `" and"` (323), and the spaces are lost.
The model was trained on the first form, so the second one hurts its predictions.

### 4.2 Never implement BPE yourself

The model only understands ids produced by **its own** tokenizer, with its
exact merges, vocabulary and pre-tokenization rules. A hand-written BPE that
differs slightly gives ids the model never saw in training. Use
`Small_LLM_Model.encode()`.

### 4.3 Don't re-encode generated text

During generation, append each chosen id straight to `input_ids`. Never
decode the output to text and encode it again: re-encoding can merge or
split tokens differently from how they were generated.

Text you insert yourself (for example `{"name": "`) can be encoded and its
ids appended.

### 4.4 Encode the full prompt, not just the question

The model has to see instructions, the function definitions and the
user's question together. That full string is what gets encoded:

```
<instructions> + <function definitions> + "User: What is the sum of 2 and 3?" + <answer start>
```

---

## 5. The vocabulary file

`Small_LLM_Model.get_path_to_vocab_file()` returns the path to `vocab.json`,
a JSON object mapping **token string → id**:

```json
{ "What": 3838, "Ġis": 374, "Ġthe": 279, "Ġsum": 2629, ... }
```

Measured facts:

| | Count |
|---|---|
| Entries in `vocab.json` | 151,643 (ids 0 – 151,642) |
| Logits returned by the model | 151,936 |
| Tokens with usable UTF-8 text | 150,195 |

**Why there are more logits than vocab entries:** ids from 151,643 up are
**special tokens** (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, …) and
padding. They are not in `vocab.json`. In constrained decoding, **any id
without text is invalid**: set its logit to `-inf`.

**Special tokens in prompt text are recognised.** `encode("<|im_start|>user")`
gives `[151644, 872]`. So you can wrap your prompt in Qwen's chat format if
you want to:

```
<|im_start|>system
...instructions + function definitions...<|im_end|>
<|im_start|>user
What is the sum of 2 and 3?<|im_end|>
<|im_start|>assistant
```

**Direction.** The file maps string → id, but generation needs **id → text**
("what text would this candidate token add?"). Build that reverse dict
**once at startup**; rebuilding it on each step would be too slow.

---

## 6. The SDK methods

| Method | Returns | Use |
|---|---|---|
| `encode(text)` | `torch.Tensor`, shape `[1, n]` | text → ids. Take row 0 and call `.tolist()` |
| `decode(ids)` | `str` | ids → text (optional, handy for debugging) |
| `get_logits_from_input_ids(ids)` | `list[float]`, length 151,936 | scores for the next token |
| `get_path_to_vocab_file()` | `str` | path to `vocab.json` |
| `get_path_to_merges_file()` | `str` | path to `merges.txt` (not needed) |

**Torch-free conversion.** The subject forbids using `torch` directly. The
tensor's own `.tolist()` method gives a plain `list[list[int]]` without
importing torch:

```python
ids: list[int] = [int(i) for i in model.encode(text)[0].tolist()]
```

**Private attributes are forbidden.** `model._tokenizer` would give direct
access to the tokenizer, but the subject forbids private SDK members. Token
texts therefore come from our own `Vocabulary`.

---

## 7. Design of `src/tokenization/`

### 7.1 Structure

```
src/
├── __init__.py
└── tokenization/
    ├── __init__.py      re-exports Vocabulary, EncodedPrompt, PromptEncoder
    ├── vocabulary.py    id ↔ text from vocab.json (no model needed)
    └── encoder.py       wraps Small_LLM_Model, produces EncodedPrompt
```

**Why two modules:**

- `vocabulary.py` is pure data. It reads a file and decodes tokens, has no
  model dependency, and is also used by the constrained decoder later.
- `encoder.py` depends on the model.
  Keeping them apart means the decoder can import only `Vocabulary`.
- `__init__.py` re-exports both, so callers write
  `from src.tokenization import PromptEncoder` and don't care which file a
  class lives in.
- The package does **not** import the JSON loaders. `encode_all()` takes
  plain strings, and `main` connects the two.

### 7.2 Classes

**`Vocabulary`** (`vocabulary.py`)

| Member | Purpose |
|---|---|
| `id_to_text: dict[int, str]` | token id → decoded text |
| `size: int` | number of logits (151,936) |
| `from_file(path, size)` | build from `vocab.json` with byte-level decoding |
| `text_of(id) -> str \| None` | text of one token, `None` if special or partial |
| `decode(ids) -> str` | join the text of several tokens |

**`EncodedPrompt`** (`encoder.py`)

| Member | Purpose |
|---|---|
| `text: str` | the exact string that was encoded |
| `input_ids: list[int]` | ids to feed to `get_logits_from_input_ids` |
| `tokens: list[str \| None]` | text of each id, same order and length |

**`PromptEncoder`** (`encoder.py`)

| Member | Purpose |
|---|---|
| `model: Small_LLM_Model` | the loaded SDK model |
| `vocabulary: Vocabulary` | lookup for this model |
| `load(device=None)` | load model + vocabulary; failures become `RuntimeError` |
| `encode(text) -> EncodedPrompt` | encode one whole string |
| `encode_all(texts) -> list[EncodedPrompt]` | encode each string separately |

Usage:

```python
from src.tokenization import PromptEncoder

encoder = PromptEncoder.load()            # or load(device="cpu")
encoded = encoder.encode_all(p.prompt for p in prompt_loader(path))
encoded[0].input_ids   # [3838, 374, 279, 2629, 315, 220, 17, 323, 220, 18, 30]
encoded[0].tokens      # ['What', ' is', ' the', ' sum', ' of', ' ', '2', ' and', ' ', '3', '?']
```

### 7.3 How pydantic and OOP help here

| Feature | Where | Benefit |
|---|---|---|
| `frozen=True` | all three classes | objects can't be changed by accident after creation |
| `model_validator` | `Vocabulary` | every id must be below `size`, which catches the wrong vocab file |
| `Field(min_length=1)` | `EncodedPrompt` | no empty text, no empty id list |
| `model_validator` | `EncodedPrompt` | one token text per id |
| `arbitrary_types_allowed=True` | `PromptEncoder` | lets pydantic hold the SDK class (checked with `isinstance`) |
| `@classmethod` constructors | `from_file`, `load` | building and validating happen in one place |
| one `RuntimeError` in `load()` | `PromptEncoder` | the program never crashes with a raw traceback (subject rule) |

**About the "tokenise first, then encode token by token" idea:** the SDK
does both steps in `encode()`, and the tokenizer object is private. So the
order is: get the ids from `encode()`, then look up each id's text in
`Vocabulary`. You still get the list of tokens, built in the correct order.

---

## 8. Project setup notes

- **`llm_sdk` is a local dependency** (`uv add --editable ./llm_sdk`), so
  `uv sync` installs it. Without it, `from llm_sdk import Small_LLM_Model`
  fails, because Python picks up the outer `llm_sdk/` folder (no
  `__init__.py`) as a namespace package.
- **mypy config in `pyproject.toml`:**
  - `namespace_packages = false` stops mypy from treating the outer folder as
    the package.
  - An override with `ignore_missing_imports` for `llm_sdk`, because it ships
    no type information (`py.typed`).
- **GPU and `accelerate`:** when a CUDA GPU is detected, the SDK loads with
  `device_map="auto"`, which requires the `accelerate` package. Either
  `uv add accelerate`, or use `PromptEncoder.load(device="cpu")`. On CPU the
  0.6B model loads in about a second.

---

## 9. Pitfalls checklist

- [ ] Encode the **whole** prompt in one call, never piece by piece.
- [ ] Never re-encode generated text; append ids directly.
- [ ] Decode tokens with the full byte table, not just `Ġ`/`Ċ`.
- [ ] Ids from 151,643 up (special tokens) have no text, so mask them.
- [ ] Build the id → text dict **once**, not on every step.
- [ ] No `import torch`; use the tensor's `.tolist()`.
- [ ] No private SDK attributes (`_tokenizer`, `_model`, …).
- [ ] Get the logits size from the model rather than hard-coding 151,936.

---

## 10. How the model reads the prompt: chat markers and thinking

### 10.1 The chat markers

Qwen was trained on conversations written in the **ChatML** format:

```
<|im_start|>system
You choose the one function...<|im_end|>
<|im_start|>user
What is the sum of 2 and 3?<|im_end|>
<|im_start|>assistant
```

| Marker | Id | Meaning |
|---|---|---|
| `<\|im_start\|>` | 151644 | opens a message; the next word (`system`, `user`, `assistant`) says who speaks |
| `<\|im_end\|>` | 151645 | closes a message; also what the model picks when its reply is finished |
| `<think>` / `</think>` | 151667 / 151668 | open and close Qwen3's reasoning section |

"im" stands for "input message". Each marker is **one special token**: it
has no entry in `vocab.json`, and `Vocabulary.text_of()` returns `None` for it.

In `src/prompt/builder.py` they are module-level constants (Python has no
macros; `UPPER_CASE` means "set once, never changed"):

| Constant | Value | Role |
|---|---|---|
| `IM_START` | `"<\|im_start\|>"` | opens each message |
| `IM_END` | `"<\|im_end\|>"` | closes each message; the decoder must never allow it inside the JSON |
| `EMPTY_THINK` | `"<think>\n\n</think>\n\n"` | an empty reasoning block, so the model answers directly |
| `DEFAULT_INSTRUCTIONS` | one sentence | the task description; replaceable via `instructions=` |
| `_SPECIAL_TOKEN` | a regex matching any `<\|…\|>` marker | rejects questions containing a marker (internal, compiled once) |

Named constants mean a typo fails with a `NameError` and doesn't silently
produce a broken prompt. The decoder and the tests import the same values.

### 10.2 Two common misunderstandings

**The model does not add the markers; our code does.** The SDK's `encode()`
encodes exactly the string it's given and adds nothing. The markers are
there only because `PromptBuilder` writes them. The model **recognises** the
pattern, because it saw millions of conversations in this format during
training. Without markers it would simply continue the text, like
autocomplete.

**"Think mode" is not a separate mode; it's just generated text.** Nothing
switches on inside the model. After `<|im_start|>assistant\n`, Qwen3's
highest-scoring next token is `<think>`, because it was trained to reason
first. Everything up to `</think>` is ordinary token-by-token generation.
Writing an empty `<think>\n\n</think>\n\n` ourselves tells the model the
thinking is already over. Instructions can *influence* the thinking like
any other generated text, but they can't *control* it.

### 10.3 Experiment: what the model writes without constraints

The same question, greedy decoding (highest logit at every step), no
masking, on CPU:

**A. Prompt ends at `<|im_start|>assistant\n` (thinking allowed):**
152 tokens in 141 s.

```
<think>
Okay, the user is asking for the sum of 2 and 3. Let me check which function to use.
... so the correct function here is fn_add_numbers. The parameters required are a and b,
both numbers. The user provided 2 and 3, so I need to extract a=2 and b=3. ...
</think>

fn_add_numbers(a=2, b=3)<|im_end|>
```

**B. Prompt ends with the empty think block (our builder):**
39 tokens in 29 s.

```
The function that answers the user's request is `fn_add_numbers(a: number, b: number) -> number`.
The arguments are `a=2` and `b=3`.<|im_end|>
```

What this shows:

- **The model knows the answer** in both runs (`fn_add_numbers`, `a=2`,
  `b=3`), so the prompt does its job.
- **Neither output is valid JSON.** This is why the subject forbids relying
  on the model's own formatting.
- **Thinking is expensive.** About 0.8–0.9 s per token on CPU, because the
  SDK re-runs the model over the whole sequence at every step. Thinking
  costs about 2 minutes per question, about 25 minutes for all 11 prompts.

### 10.4 Why thinking is not the basis of constrained decoding

| | Thinking | Constrained decoding |
|---|---|---|
| Where it happens | in the model's output text | in **our code, on the logits** |
| How it works | the model writes whatever it chooses | invalid tokens get `-inf` before choosing |
| Guarantees | nothing | valid JSON that matches the schema |
| Cost | ~150 extra tokens per question | only the tokens the model must choose |

The constraint never *asks* the model to behave; it makes invalid tokens
impossible. So thinking is switched off and the two jobs are split:

> **The prompt makes the right answer likely.
> The constraints make the right shape certain.**

### 10.5 The full sequence with the decoder in charge

```
<|im_start|>system                                  ┐
You choose the one function ...                     │
Available functions:                                │  written by PromptBuilder
- fn_add_numbers(a: number, b: number) -> number    │  (the model only reads this)
- ...<|im_end|>                                     │
<|im_start|>user                                    │
What is the sum of 2 and 3?<|im_end|>               │
<|im_start|>assistant                               │
<think>\n\n</think>\n\n                             ┘
{"name": "                                          ← forced by the decoder
fn_add_numbers                                      ← model chooses; only valid names allowed
", "parameters": {"a":                              ← forced (keys come from the definition)
 2                                                  ← model chooses; only number tokens allowed
, "b":                                              ← forced
 3                                                  ← model chooses; only number tokens allowed
}}                                                  ← forced → stop
```

The model chooses only about 5–10 tokens per question; everything else is
fixed text added by the decoder. That makes it fast, and the output is
always valid JSON.

### 10.6 Practical notes

- **The model cache gets wiped.** `~/.cache` points to
  `/goinfre/<login>/.cache`, which is cleaned regularly. The next run then
  downloads the model again (about 1.5 GB).
- **`HF_HUB_OFFLINE=1`** avoids network checks and the "unauthenticated
  requests" warning, but only while the model is still cached.
- **No `HF_TOKEN` is needed:** Qwen3-0.6B is public. Never put a token in
  the code or the repository.

---

## 11. Next step: constrained decoding (preview)

The `Vocabulary` exists for this step. At each generation step:

1. Get the logits for the current `input_ids`.
2. For each candidate id, look up `vocabulary.text_of(id)`.
3. Keep the id only if *current output + that text* can still become valid
   JSON that matches the schema:
   - **function name:** the text must stay a prefix of one of the names in
     `functions_definition.json`
   - **number parameter:** only digits, `.`, `-`, or the closing delimiter
   - **string parameter:** any text, until an unescaped closing `"`
4. Set every other logit to `-inf`, pick the highest remaining one, append it.

Write the fixed structure (`{"name": "`, `", "parameters": {`, key names)
yourself, and let the model generate only the parts it has to choose: the
function name and the argument values.
