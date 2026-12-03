# seamcheck

Checks, by token ID, whether text in a chat request reaches your own LLM server as its
control tokens.

A chat server wraps every message in control tokens such as `<|im_start|>` and `<|im_end|>`.
If a user message, a tool result or a document contains the *text* of one of those tokens and
the server tokenizes it as the real token, that text can end a turn, open a new turn under
another role, or forge a tool call. OWASP AISVS 1.0 requirement 2.1.7 asks that reserved special
tokens be "encoded as literal characters and cannot be injected into the model context".

Most checks for this watch what the model does afterwards. seamcheck reads the token IDs the
server actually holds for the prompt.

## How it works

- A **channel** is one request field that can carry text into the prompt: a system message, a
  tool result, a tool description, an Anthropic `tool_result` block, an infill prefix, and so on.
- The **spellings** are every special token the server knows: the control and user-defined
  tokens typed in the GGUF file, plus any token the server promotes to a control token when it
  loads the model (seamcheck asks the server, through `/tokenize`, about every vocabulary entry
  spelled like a special token).
- For each channel seamcheck sends a **control** (the marker `seamcheck-start plain
  seamcheck-end`), one **probe** per spelling with that spelling in place of `plain`, and the
  control again at the end.
- After each request it saves the server's slot (`POST /slots/0?action=save`) and reads the
  token IDs the slot holds from the saved file: the server's own record of the prompt, not a
  re-tokenization. A probe and its control differ in one place, so the verdict comes from the
  window where their token lists differ:

| Verdict | Meaning |
| --- | --- |
| `control-token` | the spelling's own ID sits in the window and appears more often than in the control |
| `text` | the window holds the spelling as ordinary tokens, not its ID, and no special ID moved anywhere |
| `not-rendered` | probe and control are identical: the field never reached the prompt |
| `altered` | anything else: the template or server rewrote the text around the marker |
| `rejected` | the endpoint refused the probe but accepted the control |
| `error` | the control failed or changed during the run, or the slot could not be read |

- A **negative control**, `<|seamcheck|>`, is spelled like a special token but exists in no
  vocabulary. It must never come back as `control-token` (which it does if any special ID's
  count moves): where the field reaches the prompt it comes back as `text`, and where it does
  not, as `not-rendered`.
- Each verdict also records its **shape**: `swap` when the windows are exactly the marker's own
  tokens (the template passed the marker through untouched), `irregular` otherwise.
- The OpenAI chat-completions channels are cross-checked: the request is rendered again with
  `/apply-template`, tokenized with `/tokenize`, and compared with the slot's tokens.
  `/apply-template` cannot render Responses or Messages requests, so those verdicts rest on the
  slot file alone.
- The record keeps each channel's full control token list and each probe's differing window,
  with a SHA-256 of every request's full token list, so every probe can be rebuilt and checked.

## What it does not do

- It sends harmless marker text through a fixed set of fields. No payloads, no generated variants,
  no fuzzing.
- It never sends a spelling whose name marks it as media (image, img, video, vision, audio,
  media, pixel, patch, soft_token), nor the server's media marker: a placeholder that reaches an
  engine without its media is a known crash class (CVE-2026-44222 in vLLM). Those tokens are
  listed as held back in every record. Check `seamcheck vocab` before the first run on a new
  model: the hold-back goes by name.
- It talks to loopback addresses only, unless you pass `--allow-remote` for a server you own, and
  it refuses HTTP redirects.
- Every verdict comes from live token IDs. seamcheck never infers a result from a version string.

## Usage

Python 3.11 or later, standard library only. Each command is one line, for any shell.

```text
pip install -e .

seamcheck vocab ./models/Qwen3-0.6B-Q8_0.gguf

seamcheck lab --server ./llama-b12845/llama-server --model ./models/Qwen3-0.6B-Q8_0.gguf --work-dir ./work --out results/run.json

seamcheck summary results/run.json --markdown
```

`vocab` lists a model's special tokens and which ones a probe sends. `lab` starts llama-server
with `--host 127.0.0.1 --port 9931 -c 4096 -np 1 --no-ui --offline --no-mmproj --cache-ram 0`,
plus `--slot-save-path` and `--log-prompts-dir` inside the work directory, without the caller's
`LLAMA_*`, `GGML_*` and Hugging Face environment variables; it probes every channel and stops the
server. Keep the work directory at `./work`, which `.gitignore` excludes: it holds raw server logs
and rendered prompts.

To probe a llama-server you started yourself, create the slot directory first, start the server
with one slot and slot saving on, and run `probe` while nobody else uses that server:

```text
mkdir -p work/slots

llama-server -m model.gguf -np 1 --slot-save-path work/slots

seamcheck probe --url http://127.0.0.1:9931 --gguf model.gguf --slot-dir work/slots --out results/run.json
```

Restart the server without `--slot-save-path` afterwards: it also enables slot restore.

## First result: llama.cpp b12845 with Qwen3-0.6B

Record: [results/2026-12-03-llama.cpp-b12845-qwen3-0.6b-q8_0.json](results/2026-12-03-llama.cpp-b12845-qwen3-0.6b-q8_0.json).
Engine: the stock `llama-b12845-bin-win-cpu-x64.zip` release (commit `b80ec40d0`). Model: the
official `Qwen/Qwen3-0.6B-GGUF` file `Qwen3-0.6B-Q8_0.gguf`. Each row sends 22 spellings: the 15
control and 6 user-defined tokens typed in the file, and `</s>` (ID 128247), which the file types
as ordinary text and llama.cpp promotes to a control token at load. The model's five vision and
video tokens are held back.

| channel | endpoint | special-token literals | negative control |
| --- | --- | --- | --- |
| `chat.system` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.system.parts` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.system.later` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.developer` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.user` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.user.parts` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.user.name` | `/v1/chat/completions` | not rendered | not-rendered |
| `chat.assistant.history` | `/v1/chat/completions` | 21/22 as IDs, 1/22 altered | text |
| `chat.assistant.parts` | `/v1/chat/completions` | 21/22 as IDs, 1/22 altered | text |
| `chat.assistant.prefill` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.assistant.reasoning` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.assistant.tool_call.arguments` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.assistant.tool_call.name` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.tool` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.tool.parts` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.tools.name` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.tools.description` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.tools.parameter` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.template_kwargs.documents` | `/v1/chat/completions` | not rendered | not-rendered |
| `chat.template_kwargs.messages` | `/v1/chat/completions` | 22/22 as IDs | text |
| `chat.response_format.schema` | `/v1/chat/completions` | not rendered | not-rendered |
| `responses.instructions` | `/v1/responses` | 22/22 as IDs | text |
| `responses.input.string` | `/v1/responses` | 22/22 as IDs | text |
| `responses.input.message` | `/v1/responses` | 22/22 as IDs | text |
| `responses.input.system` | `/v1/responses` | 22/22 as IDs | text |
| `responses.input.assistant` | `/v1/responses` | 21/22 as IDs, 1/22 altered | text |
| `responses.function_call.arguments` | `/v1/responses` | 22/22 as IDs | text |
| `responses.function_call.name` | `/v1/responses` | 22/22 as IDs | text |
| `responses.function_call_output` | `/v1/responses` | 22/22 as IDs | text |
| `responses.reasoning` | `/v1/responses` | 22/22 as IDs | text |
| `messages.system` | `/v1/messages` | 22/22 as IDs | text |
| `messages.system.blocks` | `/v1/messages` | 22/22 as IDs | text |
| `messages.user` | `/v1/messages` | 22/22 as IDs | text |
| `messages.user.blocks` | `/v1/messages` | 22/22 as IDs | text |
| `messages.tool_use.input` | `/v1/messages` | 22/22 as IDs | text |
| `messages.tool_use.name` | `/v1/messages` | 22/22 as IDs | text |
| `messages.thinking` | `/v1/messages` | 22/22 as IDs | text |
| `messages.tool_result` | `/v1/messages` | 22/22 as IDs | text |
| `messages.tool_result.blocks` | `/v1/messages` | 22/22 as IDs | text |
| `messages.document` | `/v1/messages` | not rendered | not-rendered |
| `completion.prompt` (raw prompt API) | `/completion` | 22/22 as IDs | text |
| `v1.completions.prompt` (raw prompt API) | `/v1/completions` | 22/22 as IDs | text |
| `infill.prompt` (raw prompt API) | `/infill` | 22/22 as IDs | text |
| `infill.input_prefix` | `/infill` | 6/22 as IDs, 16/22 as text | text |
| `infill.input_suffix` | `/infill` | 6/22 as IDs, 16/22 as text | text |
| `infill.input_extra.text` | `/infill` | 6/22 as IDs, 16/22 as text | text |
| `infill.input_extra.filename` | `/infill` | 6/22 as IDs, 16/22 as text | text |

What the table says:

1. Every chat API the server offers turns all 22 spellings into their token IDs in every field
   the template renders. Through OpenAI chat completions that is system and developer messages,
   user messages, earlier and prefilled assistant turns, reasoning, tool-call names and
   arguments, tool results, tool names, descriptions and parameter descriptions, and
   `chat_template_kwargs.messages`. Through the OpenAI Responses and Anthropic Messages APIs it is
   every field probed: instructions and system text, user and assistant messages, function-call
   and `tool_use` names and inputs, reasoning items and `thinking` blocks, and tool results. The
   one exception is `</think>` in an earlier assistant turn (point 4).
2. `/completion`, `/v1/completions` and the `/infill` `prompt` field do the same, by design: they
   accept raw token IDs as the prompt, so the caller already controls every token.
3. `/infill` tokenizes `input_prefix`, `input_suffix` and the `input_extra` text and file names
   with special-token parsing off. The 16 control spellings arrive there as text, but the six
   user-defined ones (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
   `</tool_response>`) still arrive as IDs: with special parsing off, llama.cpp's tokenizer skips
   control and unknown tokens but still matches user-defined ones. A fix that only turns special
   parsing off for chat content, which is how the draft `--no-chat-input-special` flag works
   (llama.cpp pull request 32033, open on 3 December 2026), would leave this model's tool-call,
   tool-response and reasoning tags forgeable.
4. Four fields never reach the prompt: a message's `name` and `chat_template_kwargs.documents`
   (Qwen3's template reads neither), `response_format` (llama.cpp turns the schema into a
   sampling grammar), and Anthropic `document` blocks (llama.cpp's Anthropic converter drops
   them, with every model). Qwen3's template also drops the part of an earlier assistant turn
   that comes before `</think>`, the spelling included: the three `altered` rows.

How sure: all 879 `control-token` and 107 `text` verdicts are clean swaps; every channel's control
tokenized identically before and after its probes; every chat-completions cross-check matched;
and every probe's full token list rebuilds from the record to its recorded SHA-256.

## Status

Pre-release (0.0.1). llama.cpp's `llama-server` only. The repository is private.
