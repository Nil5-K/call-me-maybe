*This project has been created as part of the 42 curriculum by nkerstin.*

# call-me-maybe

Introduction to function calling in LLMs: turning natural-language requests into
structured, schema-valid function calls with a small language model
(`Qwen/Qwen3-0.6B`) and **constrained decoding**.

## Description

Large language models produce free text, but programs need structured data. A
prompt such as *"What is the sum of 265 and 345?"* should not be answered with
`610`. It should become a machine-readable call:

```json
{
  "prompt": "What is the sum of 265 and 345?",
  "name": "fn_add_numbers",
  "parameters": { "a": 265.0, "b": 345.0 }
}
```

A 0.6B-parameter model asked to "please answer in JSON" gets this wrong often
enough to be useless. This project does not rely on the model to follow the
format. The program owns the JSON structure, and the model is only allowed to
fill in the *values*, one token at a time, from a set of tokens that keeps the
output valid.

For every prompt the program:

1. shows the model the list of available functions and the user request,
2. lets the model **choose the function name** (restricted to the names in the
   definition file),
3. lets the model **extract each argument**, restricted to the grammar of the
   declared parameter type (`string`, `number`, `integer`, `boolean`),
4. writes all calls to a single JSON file.

The function is selected by the LLM itself. There are no heuristics or keyword
matching. Every parameter name and type comes from the function definition, so
the output is schema-compliant by construction.

## Instructions

### Requirements

- Python ≥ 3.10 (see `.python-version`)
- [`uv`](https://docs.astral.sh/uv/)
- Internet access on the first run: the model weights of `Qwen/Qwen3-0.6B`
  (about 1.2 GB) are downloaded from the Hugging Face Hub and cached.
- Inference runs on `mps` (Apple Silicon), `cuda` or `cpu`, chosen
  automatically by the bundled `llm_sdk`.

### Installation

```bash
make install        # same as: uv sync
```

`uv sync` creates the virtual environment and installs `numpy`, `pydantic`, and
the local `llm_sdk` workspace package (which brings in `torch` and
`transformers` for the provided model wrapper).

### Running

```bash
make run
# same as:
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input                data/input/function_calling_tests.json \
    --output               data/output/function_calls.json
```

| Argument                | Default                                | Description                          |
| ----------------------- | -------------------------------------- | ------------------------------------ |
| `--functions_definition`| `data/input/functions_definition.json` | Available functions and their schema |
| `--input`               | `data/input/function_calling_tests.json` | Prompts to translate               |
| `--output`              | `data/output/function_calls.json`      | Where the calls are written          |

The output directory is created if it does not exist.

### Other Makefile targets

| Target             | What it does                                                    |
| ------------------ | --------------------------------------------------------------- |
| `make debug`       | Runs the program under `pdb`                                    |
| `make lint`        | `flake8` + `mypy` (typed defs required)                         |
| `make lint-strict` | `flake8` + `mypy --strict`                                      |
| `make clean`       | Removes `__pycache__` and `.mypy_cache`                         |
| `make fclean`      | `clean` and removes `.venv` (and the goinfre venv on 42 machines) |

### 42 goinfre linker

`cache_linker.sh` points the `uv` and Hugging Face caches to `/goinfre` to save
home-directory quota. It exports environment variables, so it must be
**sourced**, not executed:

```bash
source cache_linker.sh
```

## Example usage

```bash
$ make run
Wrote 11 calls to data/output/function_calls.json
```

`data/output/function_calls.json` (shape of the result):

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": { "a": 2.0, "b": 3.0 }
  },
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": { "name": "shrek" }
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": { "s": "hello" }
  }
]
```

Custom files:

```bash
uv run python -m src \
    --functions_definition my_functions.json \
    --input my_prompts.json \
    --output out/calls.json
```

A prompt that cannot be processed is reported on `stderr` and skipped. The run
continues with the remaining prompts:

```
Error: no valid token left on prompt '...'
```

Missing files, invalid JSON, and wrongly structured input end with a clear
`Error: ...` message and a non-zero exit code instead of a traceback.

### Input formats

`functions_definition.json`:

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": { "a": { "type": "number" }, "b": { "type": "number" } },
    "returns": { "type": "number" }
  }
]
```

Supported parameter types are `number`, `integer`, `string` and `boolean`.
Anything else is rejected at load time by the pydantic models in
`src/models.py`.

`function_calling_tests.json`:

```json
[{ "prompt": "What is the sum of 2 and 3?" }]
```

## Algorithm explanation

### Idea

A language model does not output text directly. At each step it outputs one
score (a *logit*) for every token in its vocabulary, and the next token is picked
from these scores. **Constrained decoding** intervenes at exactly that point.
Before a token is accepted, it is checked against a grammar. A token that would
make the output invalid can never be chosen, no matter how high the model
scores it.

### Pipeline

```
 functions + prompt ──► chat prompt (Qwen3 ChatML) ──► token ids
                                                          │
   answer so far:  {"name": "                             ▼
                      └────── gap 1: choice among function names ──► "fn_greet"
   answer so far:  {"name": "fn_greet", "parameters": {"name":
                      └────── gap 2: string value  (` "` … `"`)   ──► "shrek"
                                                          │
                                  FunctionCall(prompt, name, parameters)
```

1. **Prompt.** `prompt_builder.build_prompt` renders the Qwen3 chat template
   with a system message that lists every function as
   `- name(param: type, ...): description`, followed by the user request. An
   empty `<think></think>` block is added so the model answers directly rather
   than starting a reasoning phase.
2. **Skeleton.** `generator.generate_call` owns the JSON structure. It appends
   the fixed text (`{"name": "`, `", "parameters": {`, the parameter keys in
   definition order, separators) to a running `answer` string itself. The
   model never generates structural characters.
3. **Gaps.** Wherever a *value* belongs, `logits.fill_gap` asks the model. The
   context for each gap is `prompt ids + tokenised answer so far`. The gap kind
   depends on the schema:

   | Gap                 | Kind      | Allowed continuations                                           |
   | ------------------- | --------- | --------------------------------------------------------------- |
   | function name       | `choice`  | any prefix of one of the defined function names                 |
   | `boolean` parameter | `choice`  | prefix of ` true` or ` false`                                   |
   | `integer` parameter | `integer` | `" "?-?(0\|[1-9][0-9]*)`                                        |
   | `number` parameter  | `number`  | as `integer`, plus an optional `.digits` fraction               |
   | `string` parameter  | `quoted`  | ` "` followed by characters valid inside a JSON string, until `"` |

4. **Token selection inside a gap** (`fill_gap`):
   - Run one forward pass (`get_logits_from_input_ids`) to get the logits for
     the next token.
   - Take the `argmax`. If the token's bytes, appended to the text generated
     so far, still form a **valid prefix** of the gap's grammar
     (`can_continue`), accept it.
   - Otherwise set that logit to `-inf` and take the next best token. This
     repeats until a valid token is found. If every token is masked, a
     `ValueError` is raised.
   - Append the accepted token to the context and repeat.
5. **Stopping.** A gap ends when the chosen token contains a terminator byte
   (`"` for strings and choices, `,` `}` space or newline for numbers and
   booleans) and the text before it is already a *complete* value
   (`is_complete`). The text before the terminator is kept, and the rest of that
   token is discarded. A hard limit of `MAX_TOKENS = 200` tokens per gap stops
   runaway generation. If it is reached, the text is trimmed back to the longest
   complete value.
6. **Assembly.** Each raw value is parsed (`json.loads`), `number` values are
   coerced to `float`, and the result is stored in a pydantic `FunctionCall`.
   The final file is written with `json.dump`. **The output never contains the
   model's raw text**, only parsed values, so it is valid JSON by construction.

### Working on bytes, not strings

The Qwen tokenizer is a byte-level BPE. A single token may be a fragment of a
multi-byte UTF-8 character, or it may start with a space (`Ġ`). `vocab.py`
therefore inverts the GPT-2 byte-to-unicode table and builds
`token id → raw bytes` from the model's `vocab.json`. All grammar checks run on
those bytes. Only the finished value is decoded to text.

### Token healing at value boundaries

The skeleton is re-tokenised before every gap. If the skeleton ended in the
middle of what would normally be a single token (for example right before an
opening quote or the space in front of a number), the token boundary would be
one the model would never have produced itself. To avoid this, the boundary
character belongs to the gap: strings start with the open quote ` "`
(`OPEN_QUOTE`), and numbers and booleans may start with a space. The model can
therefore emit the natural merged token on its own. This is a form of *token
healing*.

## Design decisions

- **Program owns the structure, model owns the values.** This guarantees valid
  JSON, the correct keys, and the correct types independent of model quality.
  It also keeps the number of generated tokens small, since only the values are
  generated.
- **Greedy decoding with lazy rejection** instead of building a full
  vocabulary mask at every step. In most steps the top token is already valid,
  so the cost of constraining is one `argmax` and one prefix check. The loop only
  runs further when the model's favourite token is illegal.
- **Prefix checkers** `check_number` and
  `check_string` are small hand-written state machines that return
  `(can_continue, is_complete)`. They work on bytes, allow partial input (`-`,
  `1.`, a trailing `\`), and are easy to reason about and to type-check.
- **Terminator handling inside tokens.** A BPE token can span the end of a
  value (e.g. `5,`). `try_token` looks for a terminator inside the token and
  accepts the token if the part before it completes the value.
- **Function choice through the same mechanism.** Selecting the function is just
  a `choice` gap over the function names, so it is done by the LLM and can never
  produce an unknown name.
- **Failure isolation.** An error on one prompt is reported and skipped. It
  does not discard the other results.
- **uv workspace.** `llm_sdk` is a workspace member, so `uv sync` is all that is
  needed.

## Performance analysis

Measured on a MacBook Air (2024, Apple M3, 16 GB RAM), macOS, device `mps`,
`float16`, Python 3.10, torch 2.14.1, transformers 5.20.2, on the 11 provided
sample prompts (2026-12-20). Numbers are from a single machine and vary a little
from run to run.

| Metric                                      | Target (subject) | Measured                                |
| ------------------------------------------- | ---------------- | --------------------------------------- |
| Correct function selection                  | ≥ 90 %           | 11 / 11 (100 %)                         |
| Fully correct call (name + all arguments)   | ≥ 90 %           | 10 / 11 (91 %)                          |
| Valid, schema-compliant JSON                | 100 %            | 11 / 11 (100 %)                         |
| Total runtime, `uv run python -m src` (warm) | < 5 min          | 28.2 s (27.9 / 28.3 / 28.6 s, 3 runs)   |
| Total runtime, first run after install      | < 5 min          | 36.1 s                                  |
| Peak memory (max RSS)                       | n/a              | ≈ 2.1 GB                                |

Breakdown of one warm run:

| Phase                                      | Time                                   |
| ------------------------------------------ | -------------------------------------- |
| Python start-up and imports (torch, transformers) | ≈ 3.7 s (remainder)             |
| Load `Qwen3-0.6B`                          | 3.1 s                                  |
| Build token → bytes table (151,936 tokens)| 0.3 s                                  |
| Generation, 11 prompts                     | 21.0 s (≈ 1.9 s per prompt)            |

Generation used 148 forward passes in total (13.5 per prompt, 7 to 29), at
about 142 ms each. Simple prompts (one or two short arguments) take 1.0 to 2.0 s.
The three regex-substitution prompts take 3.3 to 4.2 s, because they extract
three string arguments (23 to 29 passes).

**Accuracy.** The one incorrect call is
`Replace all numbers in "Hello 34 I'm 233 years old" with NUMBERS`: the model
filled `regex` with the literal `"34"` instead of a pattern such as `\d+`, so only
one of the two numbers would be replaced. The call is still valid JSON of the
right shape, so this is a *semantic* error by the 0.6B model that constrained
decoding cannot fix. A more explicit prompt (for example a hint that `regex`
expects a pattern, or a few-shot example) might help, but this was not tried.

What follows from the design:

- **Reliability.** Structure, key names, and value types cannot be wrong,
  because the program writes them and the model can only choose from
  grammar-valid tokens. This was confirmed by a script that checked every
  output entry against `functions_definition.json` (exact keys, defined
  function, all parameters present, correct types): 11 of 11 passed. What
  remains is *semantic* accuracy: whether the model picks the right function and
  extracts the right substring.
- **Speed.** The cost is dominated by one forward pass of the 0.6B model per
  generated token. Measured in isolation for a 154-token prompt, a call to
  `get_logits_from_input_ids` takes about 132 ms, of which about 118 ms is the
  forward pass. Converting the 151,936 logits to a Python list takes only about
  2 ms. The SDK takes the full id list every time and exposes no KV cache, so
  each step re-processes the whole prompt. At about 1.9 s per prompt, roughly
  150 prompts would fit into the 5-minute budget (a straight extrapolation, not
  tested). This is the main optimisation target.
- **Memory.** One model instance is loaded once. The byte table for the
  whole vocabulary is built once up front. Peak resident memory was about 2.1 GB.

## Challenges faced

- **Mapping tokens to bytes.** Token strings in `vocab.json` are not plain text
  (spaces appear as `Ġ`, newlines as `Ċ`). Constraint checks need real bytes, so
  the GPT-2 byte-to-unicode mapping is inverted in `vocab.py`.
- **Tokens that cross value boundaries.** A model may prefer a token like `",`
  or `}` that closes the value *and* continues with structure. Rejecting such
  tokens pushes the model onto less likely ones. Accepting them blindly breaks the
  output. The terminator split in `try_token` handles both cases.
- **Token healing for quotes.** The opening quote is part of the string gap
  instead of the fixed skeleton, so the model can choose its natural merged
  token (` "`).
- **Number grammar with partial input.** Intermediate states like `-`, `1.` or
  `0` must be accepted as prefixes but not as complete values, and `007` must be
  rejected. Returning `(can_continue, is_complete)` separately made this
  manageable.
- **Strings with escapes and multi-byte characters.** Validation tracks
  backslash escapes across token boundaries, and decoding is deferred until the
  whole value is known, so UTF-8 characters split across tokens survive.
- **Robustness.** One bad prompt must not kill the run, and bad input files
  must produce clear messages. Hence the per-prompt `try/except`, the
  `MAX_TOKENS` safeguard, and the explicit `SystemExit` messages in
  `json_handler.py`.

## Testing strategy

There is no automated unit-test suite. The implementation is validated as
follows:

- **Static checks:** `make lint` (flake8, mypy with `--disallow-untyped-defs`)
  and `make lint-strict` (`mypy --strict`).
- **End-to-end run on the provided samples:** `make run`, then check that the
  output file exists, parses as JSON, contains exactly `prompt`, `name` and
  `parameters` per entry, that every `name` is defined, and that every parameter
  is present and has the declared type.
- **Edge cases from the subject**, tried with custom input files via
  `--input`: empty strings, large numbers, negative numbers and decimals,
  special characters and quotes in strings, regex patterns with backslashes,
  ambiguous prompts, and functions with several parameters.
- **Error paths:** missing file, malformed JSON, wrong structure (e.g.
  unsupported parameter type), empty function list, empty prompt list, and
  `Ctrl-C`.

## Limitations

- Supported parameter types: `number`, `integer`, `string`, `boolean`. There are
  no nested objects or arrays.
- Numbers use plain decimal notation (no exponents such as `1e5`). Strings do
  not support `\uXXXX` escapes. The model can still emit the characters
  themselves.
- Exactly one function call per prompt.
- `returns` is parsed and validated but not used during generation.
- Prompts are processed sequentially, with no KV cache and no batching.

## Project structure

```
.
├── Makefile                  # install / run / debug / lint / clean
├── pyproject.toml            # project + uv workspace + mypy config
├── cache_linker.sh           # 42: move uv / HF caches to goinfre
├── data/
│   ├── input/                # functions_definition.json, function_calling_tests.json
│   └── output/               # function_calls.json (generated, git-ignored)
├── llm_sdk/                  # provided Small_LLM_Model wrapper (workspace member)
└── src/
    ├── __main__.py           # CLI, orchestration, output writing
    ├── models.py             # pydantic models: FunctionDef, PromptItem, FunctionCall
    ├── json_handler.py       # loading + validation of input files, error messages
    ├── prompt_builder.py     # Qwen3 chat prompt + tokenisation
    ├── vocab.py              # token id -> bytes table (inverse GPT-2 byte mapping)
    ├── logits.py             # grammars (number/string/choice) and fill_gap()
    └── generator.py          # builds one function call: name, then each parameter
```

## Resources

### References

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B) and the
  [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [RFC 8259 – The JSON Data Interchange Format](https://www.rfc-editor.org/rfc/rfc8259)
  (grammar for numbers and strings)
- [uv documentation](https://docs.astral.sh/uv/)
- [pydantic documentation](https://docs.pydantic.dev/)
- [NumPy documentation](https://numpy.org/doc/)

### Use of AI

AI was used as a learning and planning aid (Claude, regular chat interface) and
for drafting this README (Claude Code).

Claude:
- Understanding Qwen and small LLMs in general
- Understanding how the byte-level handling of tokens works
- Understanding how to parse the vocabulary and the GPT-2 byte table
- Planning the constrained decoding approach

Claude Code:
- Drafting this README, running the sample set, and measuring performance