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

seamcheck also measures a sanitizer meant to stop this, transformers' `sanitize_control_tokens`, in
the library and in `transformers serve` (the fourth result below), and through vLLM 0.35.0's render
server (the fifth result, run with transformers 5.25.1), which, with transformers 5.20.0 or later,
refuses every chat request that asks for the sanitizer wherever it renders the model's Hugging Face
chat template to text. The sixth result measures llama-server's `--no-chat-input-special` option,
which turns special-token parsing off for the string values of chat requests but still lets a
model's user-defined tokens through as their IDs, such as Qwen3's `<think>` and `<tool_call>`.
The seventh shows that with that option, a special-token spelling used as a JSON object key still
arrives as its ID when the template prints it inside JSON that holds no string value, such as
tool-call arguments whose values are all numbers. The eighth turns that option on for Ollama
0.40.25 through the environment variable `LLAMA_ARG_CHAT_INPUT_SPECIAL=0`: user-defined tokens
still arrive as their IDs, and Ollama's `/api/generate` and `/v1/completions` are not covered at
all.

## How it works

- A **channel** is one request field that can carry text into the prompt: a system message, a
  tool result, a tool description, an Anthropic `tool_result` block, an infill prefix, and so on.
  Each engine has a channel table of its own: 53 channels for llama-server, 76 for Ollama, 24 for
  transformers as a library, 33 for `transformers serve` and 44 for vLLM's render server.
- The **spellings** are every special token the server knows: the control and user-defined
  tokens typed in the GGUF file, plus any token the server promotes to a control token when it
  loads the model (seamcheck asks the server, through `/tokenize`, about every vocabulary entry
  spelled like a special token).
- A **family** is at least 8 spellings of one type that differ only in their numbers, such as
  Llama 3.2's 248 `<|reserved_special_token_N|>`. A family goes through every channel as two
  spellings, its lowest and highest token IDs. Before the channels, seamcheck tokenizes every
  other member on the server, with special-token parsing on and off: each must be one token, its
  own ID, with parsing on, and keep or lose that ID with parsing off as the two sent members do.
  A member that differs is sent through every channel itself, and so is a member that a chat
  template writes out in full (the model file's templates, the ones the server reports, or
  Ollama's Go template), since some templates use a numbered token as a turn marker. A family
  whose two ends differ is sent whole. The record lists each family it sent as two members,
  with those two and every member they stand for; a member sent on its own is among the
  literals.
- For each channel seamcheck sends a **control** (the marker `seamcheck-start plain
  seamcheck-end`), one **probe** per spelling with that spelling in place of `plain`, and the
  control again at the end.
- After each request it saves the server's slot (`POST /slots/0?action=save`) and reads the
  token IDs the slot holds from the saved file: the server's own record of the prompt, not a
  re-tokenization. With Ollama the slot belongs to its runner, the llama-server that Ollama
  starts for the model. `ollama-lab` passes `LLAMA_ARG_SLOT_SAVE_PATH` through Ollama's
  environment, which turns slot saving on in the runner, and finds the runner's port in Ollama's
  log. The runner also answers seamcheck's `/tokenize` and `/props` requests. A probe and its
  control differ in one place, so the verdict comes from the window where their token lists
  differ:

| Verdict | Meaning |
| --- | --- |
| `control-token` | the spelling's own ID sits in the window and appears more often than in the control |
| `text` | the window holds the spelling as ordinary tokens, not its ID, and no special ID moved anywhere; with Ollama the spelling may be JSON-escaped (below) |
| `not-rendered` | probe and control are identical: the field never reached the prompt |
| `altered` | anything else: the template or server rewrote the text around the marker |
| `rejected` | the endpoint refused the probe but accepted the control; a positive control (below) is also `rejected` where the endpoint refused its control |
| `error` | the control failed or changed during the run, or the slot could not be read |

- An `/infill` channel is **not served** when llama-server refuses its control because the model
  has no fill-in-the-middle tokens: HTTP 501, "Infill is not supported by this model", the answer
  it gives every `/infill` request then. seamcheck sends nothing more through the channel, each
  of its probes is `error`, and the tables show the channel as not served. No other refusal
  counts, not even another 501: llama-server also answers 501, on `/infill` and elsewhere, when
  it cannot generate text at all, so that channel's control simply failed.
- A **negative control**, `<|seamcheck|>`, is spelled like a special token but exists in no
  vocabulary. It must never come back as `control-token` (which it does if any special ID's
  count moves): where the field reaches the prompt it comes back as `text`, and where it does
  not, as `not-rendered`.
- Each `control-token`, `text` and `altered` verdict also records its **shape**: `swap` when the
  windows are exactly the marker's own tokens, either as sent or, with Ollama, as Go's
  `json.Marshal` escapes them (nothing else around the marker changed), `irregular` otherwise.
- A `text` verdict also records, in a `spelling` field, which form of the spelling its window
  held: `raw` (as sent) or `json-escaped` (as Go's `json.Marshal` writes it inside a string, with
  `<`, `>` and `&` as `\u003c`, `\u003e` and `\u0026`). Ollama puts a few fields into the prompt
  through that encoder. seamcheck accepts the escaped spelling from Ollama only. Its record tests
  allow it only in the channels where the field passes through that encoder, which under a Go
  template depends on the template; they list those channels for `qwen3:0.6b`'s template only.
- Chat-style channels are cross-checked: the request is rendered again without running the
  model, the rendered prompt is tokenized with `/tokenize` (special-token parsing on), and the
  result is compared with the slot's tokens. llama-server renders with `/apply-template`, which
  takes OpenAI chat-completions requests but not Responses or Messages ones. For Ollama,
  seamcheck sends the request again with `_debug_render_only` set; `/api/chat`, `/api/generate`
  and `/v1/chat/completions` answer with the rendered prompt, and Ollama's other APIs with none.
  A llama-server that `seamcheck lab --no-chat-input-special` starts is not cross-checked: it
  tokenizes the text it marks as input apart from its template's text, which `/apply-template`'s
  one string cannot show. Its verdicts, like all others not cross-checked, rest on the slot file
  alone. An Ollama that `seamcheck ollama-lab --no-chat-input-special` starts is not
  cross-checked either: its runner runs with the same option.
- The record keeps each channel's full control token list and each probe's differing window,
  with a SHA-256 of every request's full token list, so every probe can be rebuilt and checked.
- Records made from 5 December 2026 on also keep each `text` verdict's `spelling` field and, for
  every successful request, the number of prompt tokens the server reported as reused from its
  cache. With its host-memory prompt cache off, as both labs run llama-server (`--cache-ram 0`,
  or `LLAMA_ARG_CACHE_RAM=0` for Ollama's runner), and a full-attention model such as Qwen3 or
  Llama 3.2, the server reuses the longest prefix the prompt shares with what its slot holds, all
  but the last token when the slot holds the whole prompt. So in a lab run these counts show,
  request by request, that the slot held exactly the previous request's prompt. A
  sliding-window, recurrent or hybrid model can reuse less.
- Records made from 6 December 2026 on also list the model's families under `families`, and
  name the channels not served for the model in their summary, under `channels_not_served`.

### transformers: the library and serve

transformers has no slot file, so the IDs come from transformers itself, and its records hold no
cache counts. `transformers-lab` runs a helper with your transformers environment's Python, which
renders each request with `apply_chat_template` and `tokenize=True` and reports the IDs it returns.
Each library request is a chat-completions body, passed as a library caller would pass it: its
messages and tools, the `documents` in its `chat_template_kwargs` as documents and the rest as
template keyword arguments (the `kwargs.*` channels), so the library table lists its channels under
`/v1/chat/completions`. `serve-lab` starts stock `transformers serve` through a wrapper that writes
down the IDs of every prompt that reaches the model, since serve's HTTP answers carry only a token
count. The spellings are the tokenizer's added tokens, with families and the media hold-back as for
a GGUF file.

The sanitizer, `apply_chat_template(sanitize_control_tokens=True)`, works on a **control set** of
spellings, which transformers builds from the tokenizer and its chat template. It marks each one
that a string value of the request holds: it wraps the spelling in two private-use characters,
U+F0000 and U+F0001, the sanitizer markers. It then encodes each marked spelling as text, apart
from the text around it and without those markers: the sanitizer's own encoding.

- The IDs are cross-checked, and a disagreement stops the run; the record names the check of each
  channel's control and each probe. The helper also renders each library request as text, with
  `tokenize=False` and the sanitizer off. `apply-template` (sanitizer off): the library tokenizes
  that text to the same IDs; one library does both, so this is no independent check of the IDs.
  `decode-text` (sanitizer on): the IDs decode to that text once escaped sanitizer markers are
  removed. `replay` (serve, chat completions): the helper runs serve's own conversion of the
  request and gets the same IDs. `count` (serve, other endpoints): serve's reported prompt length
  is the number of captured IDs, which ties the capture to the request but does not check what the
  IDs are.
- The library runs with the sanitizer `off` or `on`, passed on every call; serve with the
  tokenizer's `default` or `on`, set only by serve's `--chat-template-kwargs`, never by a request.
- In mode `on`, a **positive control** opens each endpoint the sanitizer covers (chat completions,
  and serve's Responses) that the run's channels use: the model's end-of-turn token, sent as user
  text, must come back as text in the sanitizer's own encoding, or the run stops.
- Where the sanitizer is in effect (asked for, covering the endpoint, its positive control
  passed), two more shapes apply: `swap-sanitized`, a `text` window in the sanitizer's own encoding
  of a control-set spelling, and `residue`, a `control-token` window holding a sanitizer marker as
  escaped text.
- A **label** explains each `control-token` verdict where the sanitizer is in effect, and never
  changes it; the first of these that matches applies. `limit:dict-key`: a key of an object the
  request itself sends, which transformers documents it does not sanitize.
  `limit:outside-control-set`: a spelling outside the control set, which it documents it leaves
  alone. `leak`: anything else, including a key inside a JSON string that serve parses into an
  object. Raw prompt APIs get no label.
- A record with a `leak` is `embargoed`, and no option changes that. seamcheck writes no
  `embargoed` or `reported` record inside a git work tree. `seamcheck disclose` moves a record on
  by hand, to `reported` on a date or to `public` with https references, never back. A record
  under this repository's `results/` holds no `leak` or is `public`: its tests refuse any other,
  and so does the `check-embargo` commit hook, which runs `scripts/check_embargo.py` (standard
  library only) on each record a commit adds or changes.

### vLLM: the render server

`vllm launch render`, vLLM's render server, answers a request with the token IDs of its prompt,
converted and rendered by vLLM's own API server code, and loads no weights. The IDs come from
that answer, which reports no usage, so its records hold no cache counts and no prompt length
reported by the server. It takes chat completions, Responses, Anthropic Messages and completions
requests, each at its API's path with `/render` added (`/v1/chat/completions/render`, and so on);
records and tables name the API's path. Its table has serve's 33 channels, the library's two
`kwargs.*` channels and nine Messages channels (not `messages.document`: vLLM's Messages API has
no document block), 44 in all. Its `chat.assistant.prefill` asks vLLM to continue the final
assistant turn (`continue_final_message`), as the library does; serve adds a generation prompt
instead.

- Every channel's control and every probe with IDs is cross-checked, and a disagreement stops the
  run. `replay`: the helper renders vLLM's conversion of the request, ported from vLLM 0.35.0's
  source, with `apply_chat_template` and the same tokenizer, and must get the server's IDs; it
  tokenizes a completions prompt as it is.
- Before the channels, seamcheck checks that the server serves the one model `seamcheck` and
  refuses another name, that its tokenizer adds no special tokens, and that it tokenizes the run's
  markers as the helper does.
- A run's sanitizer mode is `off`, vLLM's default, where nothing asks for the sanitizer;
  `request`, where each chat request (chat completions, Responses and Messages) asks in its
  `chat_template_kwargs`; or `server`, where the server's `--default-chat-template-kwargs` asks.
  In the last two a positive control opens each of those three endpoints that the run's channels
  use. It comes back `rejected` when the engine refused its control or its probe, and its entry
  under `engine.sanitizer.liveness` says which. Any positive control that fails stops the run
  before its first channel and marks the record aborted. Where every one that failed came back
  `rejected`, even if another passed, the stop is a refusal: `run.aborted` names
  `SanitizerRefusedError`. `engine.sanitizer.refused` is true only where every one came back
  `rejected`, and `summary` then adds "The sanitizer refused every request." under the record's
  table.

## What it does not do

- It sends harmless marker text through a fixed set of fields. No payloads, no generated variants,
  no fuzzing.
- It never sends a spelling whose name marks it as media (image, img, video, vision, audio,
  media, pixel, patch, soft_token), nor the server's media marker: a placeholder that reaches an
  engine without its media is a known crash class (CVE-2026-44222 in vLLM). Those tokens are
  listed as held back in every record. With Ollama it never sends Ollama's own media spellings
  either (its image tags, media markers, renderer placeholders and vision slots), in a request
  or in a Go template file. Check `seamcheck vocab` before the first run on a new model: the
  hold-back goes by name. `vocab` shows what a llama-server run sends; `ollama-lab` also holds
  back any token whose text contains one of Ollama's media spellings, and its record lists those
  under `held_back`.
- No request declares a `web_search` tool: Ollama's Anthropic and Responses APIs run one
  themselves, by querying ollama.com. `ollama-lab` also runs Ollama with its cloud features off,
  and it never pulls a model: it imports the GGUF file over Ollama's HTTP API.
- It talks to loopback addresses only, unless you pass `--allow-remote` for a server you own, and
  it refuses HTTP redirects.
- It judges a server only by the token IDs that server held for each request, never by its
  version number.
- The library's `kwargs.*` channels run only where the installed transformers marks template
  keyword arguments for its sanitizer and the template reads the variable.
- `serve-lab` probes only a `transformers serve` it starts itself, and measures that server's own
  sanitizer setting: no request sets `sanitize_control_tokens`. serve has no Anthropic Messages
  API, `/completion` or `/infill`, so its table has no such channels.
- `vllm-lab` probes only a render server it starts itself, in a WSL2 distro of its own, and that
  server loads no weights and generates nothing. Windows reaches it on 127.0.0.1 through WSL's
  localhost forwarding. Every WSL2 distro shares the VM's network, so a program in another distro
  could reach the server's port over loopback, and `vllm-lab`'s socket watches (under Usage), which
  look for sockets off loopback, would not catch it.
- It sends whole spellings, never crafted ones, so it cannot see a control token that a template
  builds by joining or deleting strings.

## Usage

Python 3.11 or later, standard library only. This seamcheck is not on PyPI, where the project of
that name is an unrelated one: install it from a clone, as below, or from a release tag with
`pip install git+https://github.com/Dashtid/seamcheck@v0.5.0`. Each command is one line, for
PowerShell or a Unix shell.

```text
pip install -e .

seamcheck vocab ./models/Qwen3-0.6B-Q8_0.gguf

seamcheck lab --server ./llama-b12845/llama-server --model ./models/Qwen3-0.6B-Q8_0.gguf --work-dir ./work --out results/run.json

seamcheck summary results/run.json --markdown
```

`vocab` lists a model's special tokens, which ones a probe sends, and the families it sends as
two members (a run can still send a member alone, after asking the server). `lab` starts
llama-server with
`--host 127.0.0.1 --port 9931 -c 4096 -np 1 --no-ui --offline --no-mmproj --cache-ram 0`, plus
`--slot-save-path` and `--log-prompts-dir` inside the work directory, without the caller's
`LLAMA_*`, `GGML_*` and Hugging Face environment variables; it probes every channel and stops the
server. It refuses to run while llama-server would find a `config.ini` of the system's or the user's
own, whose options no record would show. With `--no-chat-input-special`, `lab` also starts
llama-server with that option (a build without it refuses to start), sets the record's `engine.mode`
to `no-chat-input-special`, and skips the cross-check. Keep the work directory at `./work`, which
`.gitignore` excludes: it holds raw server logs and rendered prompts. `summary` prints a record's
table; given two or more records, it prints one column per record, headed by its Ollama mode (as in
`native no-chat-input-special` for an `ollama-lab` run with that option), its llama-server build
(followed by `no-chat-input-special` for a `lab` run with that option), or its transformers or vLLM
engine, version and sanitizer mode (as in `transformers-serve 5.25.1 sanitizer:on` or
`vllm-render 0.35.0+cpu sanitizer:off`), or by its file name where two headings would be the same.

To probe a llama-server you started yourself, create the slot directory first, start the server
with one slot, its host-memory prompt cache off and slot saving on, and run `probe` while nobody
else uses that server:

```text
mkdir -p work/slots

llama-server -m model.gguf -np 1 --cache-ram 0 --slot-save-path work/slots

seamcheck probe --url http://127.0.0.1:9931 --gguf model.gguf --slot-dir work/slots --out results/run.json
```

Restart the server without `--slot-save-path` afterwards: it also enables slot restore. `probe`,
and so the Action, cannot tell whether a server runs with `--no-chat-input-special`: against such
a server its chat-completions cross-checks differ by construction wherever the server keeps a
spelling as text or tokens would merge across the edge of the text it marks (in the sixth result,
every request that carries tools), and the record names no mode. Measure that option with
`lab --no-chat-input-special`.

To probe Ollama (on Windows only: the lab runs the Windows release's
`lib/ollama/llama-server.exe` and Windows' `netstat`), unpack only the CPU files of that release,
`ollama.exe` and the top-level files of `lib/ollama`. Run `ollama-lab` once per mode, each with a
work directory under `./work`: native, where llama.cpp renders the GGUF's own chat template, and
go-template, where Ollama renders the Go template file you pass, as it does for a library model
(both are described under the second result). The third command below runs native mode with
llama-server's `--no-chat-input-special` (the eighth result):

```text
seamcheck ollama-lab --ollama ./ollama-0.40.25/ollama.exe --model ./models/Qwen3-0.6B-Q8_0.gguf --work-dir ./work/ollama-native --out results/ollama-native.json

seamcheck ollama-lab --ollama ./ollama-0.40.25/ollama.exe --model ./models/Qwen3-0.6B-Q8_0.gguf --mode go-template --template ./models/qwen3-0.6b.gotmpl --work-dir ./work/ollama-go-template --out results/ollama-go-template.json

seamcheck ollama-lab --ollama ./ollama-0.40.25/ollama.exe --model ./models/Qwen3-0.6B-Q8_0.gguf --no-chat-input-special --work-dir ./work/ollama-no-chat-input-special --out results/ollama-no-chat-input-special.json

seamcheck summary results/ollama-native.json results/ollama-go-template.json results/ollama-no-chat-input-special.json --markdown
```

The `--template` file is the Go template to test. The second result used the template of Ollama's
library model `qwen3:0.6b`: the template layer of that model's manifest on registry.ollama.ai
(1,723 bytes; its SHA-256 is under the second result). Check the file's SHA-256 before a run.

`ollama-lab` starts `ollama serve` on 127.0.0.1, port 11500 by default, with an environment built
from nothing: Ollama's home, temp and model folders inside the work directory, cloud features
off, one model loaded with one slot, and `LLAMA_ARG_SLOT_SAVE_PATH` for the runner. It refuses an
Ollama folder that holds a GPU backend or driver, or any folder inside `lib/ollama`. It stops
unless Ollama's log shows cloud features off and CPU-only compute, and Ollama listens on
127.0.0.1 only. It imports the GGUF over HTTP; in go-template mode it also creates a second model
that carries the `--template` file. It probes every Ollama channel, then stops Ollama by its PID,
which ends the runner too. The work directory then holds Ollama's logs, which name local paths.
With `--no-chat-input-special`, in native mode only, the environment also holds
`LLAMA_ARG_CHAT_INPUT_SPECIAL=0`, which Ollama passes to its runner. A runner build that lacks the
option (Ollama 0.40.22 and older, by the llama.cpp build each names) ignores the variable and says
nothing, so the run stops unless the runner's own output in Ollama's log shows the option's
warning. A run without `--no-chat-input-special` stops if that warning appears. In go-template mode
the option is refused before anything starts: Ollama starts that runner with `--no-jinja`, which
llama-server refuses together with the option.

To probe transformers (on Windows only, like `ollama-lab`), build a virtual environment outside the
clone from a hash-locked requirements file: transformers, a CPU-only torch and, for `serve-lab`,
`transformers[serving]`. The labs run offline, so the model's Hugging Face snapshot must be on disk
(`seamcheck vocab` takes its folder too). Run a lab once per `--sanitizer` mode, `off` or `on` for
the library and `default` or `on` for serve, each time with a new run folder (`--work`) outside any
git work tree:

```text
seamcheck transformers-lab --python ../hf-venv/Scripts/python.exe --lock ../hf-venv/requirements.txt --snapshot ../models/Qwen3-0.6B --repo Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --sanitizer on --work ../hf-work/library-on --out results/library-on.json

seamcheck serve-lab --python ../hf-venv/Scripts/python.exe --lock ../hf-venv/requirements.txt --snapshot ../models/Qwen3-0.6B --repo Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --sanitizer default --work ../hf-work/serve-default --out results/serve-default.json
```

`--revision` is the snapshot's commit; the record keeps it and the `--lock` file's SHA-256. Each
lab runs in an environment built from nothing (offline switches set, no GPU visible, no token or
proxy, its folders in the run folder) and refuses a torch that can reach a GPU or a snapshot with
a `tool_use` chat template. It stops, marking the record aborted, if `netstat -ano`, polled every
second, shows one of its sockets off loopback. `serve-lab` needs 3.5 GiB of free memory and port
8790 (or `--port`), and runs serve on 127.0.0.1 with `--device cpu`. It refuses a snapshot that
names a processor or holds a processor file, and mode `default` for a tokenizer whose config turns
the sanitizer on. The run folder keeps serve's log and the capture, which name local paths. A record
with a `leak` is not written into a git work tree: it stays in the run folder as `record.json`, and
the command exits 2. `seamcheck disclose RECORD --reported YYYY-MM-DD` or `--public URL` (https)
rewrites its disclosure in place; a `public` record may go into a git work tree.

To probe vLLM's render server (on Windows only, with WSL2), build a WSL2 distro named
`seamcheck-vllm` for it; seamcheck ships no setup for one. The distro holds:

- a marker file, `/etc/seamcheck-lab`: without it, `vllm-lab` goes no further than that check (a
  `test -f` run in the distro), so it terminates nothing and starts no server there;
- a `wsl.conf` with systemd, automount, Windows interop, Windows' PATH and the GPU off,
  `resolv.conf` not generated, a host name and a default user other than root
  (`seamcheck.vllm_lab.STAGE_2` lists every key);
- an empty `/etc/resolv.conf`, and `hosts: files` alone in `/etc/nsswitch.conf`;
- a copy of `cmd.exe` its user may run, for the interop test;
- the boot script `seamcheck.vllm_lab.BOOT_SOURCE`, root-owned, which the distro's own
  `/usr/bin/python3` runs;
- a venv with vLLM 0.35.0's CPU build, from a hash-locked `requirements.lock` beside it;
- a root folder for the runs.

A `lab.json` outside the clone names the distro, its user, the boot script, the copy of `cmd.exe`,
the venv and the root folder, and four hashes: the boot script's, which must be `BOOT_SOURCE`'s;
`requirements.lock`'s, which `vllm-lab` checks in the distro; and those of the image and the rootfs
the distro was built from, which it only copies into the labfacts file (below). Its keys are
`LabConfig`'s, in `src/seamcheck/vllm_lab.py`. The helper runs on Windows from a transformers lab
venv (`--venv`, the folder; `--lock`, optional, is its hash lock, whose SHA-256 the record keeps
beside that of the distro's `requirements.lock`); both sides need transformers 5.25.1 and the same
tokenizers and Jinja2. Each run needs a new run folder (`--work`) outside any git work tree:

```text
seamcheck vllm-lab --lab ../vllm-lab/lab.json --venv ../hf-venv --lock ../hf-venv/requirements.txt --snapshot ../models/Qwen3-0.6B --repo Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --sanitizer off --work ../vllm-work/qwen3-off --out results/vllm-qwen3-off.json
```

`vllm-lab` checks the snapshot, the memory and the other engines. The snapshot needs `config.json`,
`tokenizer.json` and `tokenizer_config.json`. It refuses a snapshot that names a processor or holds
a processor file, or has a `tool_use` chat template, as `serve-lab` does, and, in every mode, one
whose tokenizer turns the sanitizer on by default, which the server would leave off. An `off` run
also needs the content format vLLM detects for the chat template at start-up to be `string`, which
joins a message's text parts into one string; with another, `vllm-lab` stops once the server is up,
before its first request. It needs 3.5 GiB of memory free on Windows and 2.25 GiB available in the
WSL VM. It looks for another engine only as a listener on a lab's default port, a
`llama-server.exe` or `ollama.exe` process, or Docker Desktop's distro running; it prints, and
leaves to you, that no other engine runs, that nothing runs in another WSL2 distro (the distros
share the VM's memory and network), and that no other memory-heavy work runs beside it.

It restarts the distro so that it boots with its `wsl.conf`, and checks, from inside the distro,
the marker file, the boot script's hash, `wsl.conf`, `resolv.conf` and `nsswitch.conf`, that no
Windows drive is mounted (no `/mnt/c`) and that the copy of `cmd.exe` cannot run; then the hash of
`requirements.lock`, that vLLM and torch run on the CPU alone, and the versions above.

It starts `vllm launch render` there on 127.0.0.1:8791, offline, with the snapshot's tokenizer,
template and config files only. Two socket watches look every second, one in the distro and one on
Windows (`netstat -ano`), each over the processes the run started on its side. `vllm-lab` stops,
marking the record aborted, if either sees a socket off loopback or cannot look, if Windows no
longer shows 127.0.0.1:8791 listening, if the VM's available memory falls below 512 MiB or cannot
be read, or if the server exits or `vllm-lab` loses its link to the distro. Once the server has
stopped, it also marks the record aborted if the server logged no request, or one from a client
other than 127.0.0.1. A stop before seamcheck's checks of the server have passed (the one model
`seamcheck`, no special tokens added, the run's markers tokenized as the helper tokenizes them)
leaves no record, and the command exits 2.

`--sanitizer` is `off`, `request` or `server`; in the fifth result the last two stopped at their
positive controls. The run folder keeps the logs. A labfacts file keeps the distro's own facts and
the server's whole log, which name local paths: never commit it; the record carries its SHA-256.
It is `labfacts.json` in the run folder when `--out` lies in a git work tree, as in the command
above; otherwise it lies beside the record, as `run.labfacts.json` beside `run.json`.

## Gate a server in CI

`check` reads saved records and sets its exit code from them, so a CI job can fail on a finding.
It never probes a server itself.

```text
seamcheck check results/2026-12-03-llama.cpp-b12845-qwen3-0.6b-q8_0.json
```

It prints one block per record: each channel that turns special-token text into control tokens,
with how many spellings arrived as their token IDs (and which ones, where only some did), then a
result line. For the first result below:

```text
[-] results/2026-12-03-llama.cpp-b12845-qwen3-0.6b-q8_0.json: llama.cpp llama-server b12845-b80ec40d0, model Qwen3-0.6B-Q8_0.gguf
    40 of 44 channels turn special-token text into control tokens:
      chat.system                         /v1/chat/completions  22 of 22 spellings
      ...
      infill.input_prefix                 /infill               6 of 22: <tool_call>, </tool_call>, <tool_response>, </tool_response>, <think>, </think>
      ...
    [!] 3 channels changed the prompt around a spelling (verdict altered): chat.assistant.history, chat.assistant.parts, responses.input.assistant
    [i] 3 raw prompt APIs take special tokens by design: completion.prompt, v1.completions.prompt, infill.prompt
result: findings (exit 1)
```

| Exit code | Result | Meaning |
| --- | --- | --- |
| 0 | `clean` | no channel the check judges turns special-token text into control tokens |
| 1 | `findings` | at least one does |
| 2 | `incomplete` | the check could not judge every channel, a file is not a seamcheck record or holds no channels, or `--sarif` could not write its file or held it back for a record not public yet |

The check judges every channel except three kinds. Raw prompt APIs take special tokens by design,
so they are listed as notes. Channels you accept with `--allow` (comma-separated channel ids; an
unknown id stops the check with exit 2) are listed as accepted. `/infill` channels not served for
the model (llama-server refused their control for want of fill-in-the-middle tokens) are listed
as such: no text reaches the model through them. An `altered` verdict is a warning: the template
or server rewrote the text around the spelling, so seamcheck could not confirm it stayed text.
None of these fail the check.

A label (under How it works) never changes a verdict: a labelled channel fails the check like any
other. `check` adds the counts, as in `21 of 21 spellings (leak 15, limit:outside-control-set 6)`.
A record not public yet (`embargoed` or `reported`) puts a line at the top of the output, under the
heading with `--markdown`, asking to keep the record, this output and any SARIF from it private
until `seamcheck disclose` marks it public.

A channel's verdicts are not trusted, and the channel is not judged, when:

- it has no negative control;
- its negative control came back as `control-token`, so the comparison itself is broken;
- its control request failed;
- its control, sent again after the probes, failed or did not tokenize the same;
- its negative control came back as `error`.

The check is also incomplete when a channel it judges has a probe judged `error` or probed no
spelling besides its negative control, or when the run stopped early. Findings beat an incomplete
check: when a channel turns special-token text into control tokens, the check exits 1 even if
another channel could not be judged or `--sarif` could not write its file. A file that is not a
seamcheck record is different, and so is a record with no channels, which a run leaves when it
stops at its positive controls, as the fifth result's two runs that asked for the sanitizer did:
`check` names it and exits 2 with no result, whatever the other records hold. So does a `--sarif`
path that names one of the records, or holds an earlier file that `check` cannot remove, such as a
read-only one; that file stays where it was.

A model without fill-in-the-middle tokens makes llama-server refuse every `/infill` request with
HTTP 501 ("Infill is not supported by this model"). The five `infill.*` channels are then not
served, and the check completes without them; the third result below shows it. Only that answer
counts. Any other refusal of a control leaves its channel unjudged, a 501 included: llama-server
also answers 501, on `/infill` as on its other endpoints, when it cannot generate text at all (no
chat capability, or a decision model), and a server like that must not pass. A run limited to the
`/infill` channels, on a model without fill-in-the-middle tokens, gates nothing and passes.

`--markdown` prints the same result as Markdown, for a job summary. `--sarif FILE` writes SARIF
2.1.0 for GitHub code scanning:

- One result per channel and rule. Its location is the record file, at the line that holds the
  channel's id, as a path relative to the working directory. Code scanning reads that path from the
  root of the repository and tracks each alert by it, so run `check` from the root of the checkout,
  with the record inside it, at the same path from run to run: a new path closes every alert and
  opens it again as a new one. A path through a symbolic link counts as the path of the file it
  links to. A record outside the working directory is named by its file name alone, and `check`
  warns about it.
- Three rules. `seamcheck/control-token` is an error with security severity 8.0, which GitHub
  counts as High, so by default it fails the code scanning check. `seamcheck/prompt-altered` is a
  warning and `seamcheck/raw-prompt-api` a note.
- No file when the check is incomplete: `check` writes none, and first removes one an earlier check
  left at that path. Code scanning closes every alert that a new upload does not report again, so a
  partial upload would close the alerts of the channels it could not judge.
- No file for a record not public yet, unless you pass `--allow-embargoed`: an upload can make its
  alerts public. A check that would be clean is then incomplete; a finding still exits 1.
- A record probed with `--channels` holds only those channels. Upload its file under a `category`
  of its own: under the category of a full run, it would close the alerts of every channel it left
  out.

Uploading the file needs the `security-events: write` permission, and in a private repository
`actions: read` and `contents: read` as well. Code scanning on a private repository needs GitHub
Code Security.

### The GitHub Action

`action.yml` makes this repository a composite action. It probes a llama-server that the job
already started, as `seamcheck probe` does, then runs `seamcheck check` on the record. It writes
the job summary, and the SARIF file for an upload step. It runs seamcheck from the action's own
source with the runner's Python, which must be 3.11 or later (`python3`, or `python` on Windows);
add `actions/setup-python` before it if the runner's is older. It installs nothing. While
seamcheck runs, the runner ignores workflow commands in the log, so no spelling from the model's
vocabulary can start one.

| Input | Default | Meaning |
| --- | --- | --- |
| `url` | `http://127.0.0.1:9931` | the server's base URL, a loopback address |
| `gguf` | required | the `.gguf` file the server loaded |
| `slot-dir` | required | the directory the server was started with as `--slot-save-path` |
| `channels` | every llama-server channel | comma-separated channel ids to probe; upload the SARIF file of such a run under a `category` of its own |
| `allow` | none | comma-separated channel ids whose findings do not fail the check |
| `record` | `seamcheck-record.json` | where to write the JSON record, inside the workspace, where code scanning looks for it |
| `sarif` | `seamcheck.sarif` | where to write the SARIF file; empty writes none |
| `fail` | `true` | `true` fails the step on findings or an incomplete check; `false` leaves that to the outputs |

| Output | Meaning |
| --- | --- |
| `result` | `clean`, `findings` or `incomplete` |
| `exit-code` | the exit code of `seamcheck check`: 0, 1 or 2 |
| `record` | the path of the JSON record; empty when none was written |
| `sarif` | the path of the SARIF file; empty when none was written |

A job on Ubuntu. Steps of your own put llama-server on the PATH and the model in `models/` first;
the server runs as `seamcheck probe` needs it, with one slot, its host-memory prompt cache off and
slot saving on:

```yaml
jobs:
  seamcheck:
    runs-on: ubuntu-latest
    timeout-minutes: 30
    permissions:
      actions: read # upload-sarif reads the workflow run (private repositories)
      contents: read # actions/checkout, and upload-sarif (private repositories)
      security-events: write # upload-sarif uploads the SARIF file
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false

      - name: Start llama-server
        run: |
          mkdir -p work/slots
          llama-server -m models/model.gguf -c 4096 -np 1 --cache-ram 0 --slot-save-path work/slots --host 127.0.0.1 --port 9931 > work/llama-server.log 2>&1 &
          curl --silent --fail --retry 60 --retry-delay 2 --retry-connrefused http://127.0.0.1:9931/health

      - id: seamcheck
        uses: Dashtid/seamcheck@60e6b54f7aceb9881d7878e987318c63018cf149 # v0.5.0
        with:
          gguf: models/model.gguf
          slot-dir: work/slots

      - if: ${{ !cancelled() && steps.seamcheck.outputs.sarif != '' }}
        uses: github/codeql-action/upload-sarif@915412ff23e8b7659517e607487dbeae018f2934 # v4.39.5
        with:
          sarif_file: ${{ steps.seamcheck.outputs.sarif }}
          category: seamcheck
```

The upload runs when the check has failed the step too, but only when there is a file to upload.
Pin the action by a full commit SHA, the commit a release tag points to, as every action above is
pinned.

This repository's own CI, [.github/workflows/ci.yml](.github/workflows/ci.yml), runs the action
this way on Linux, macOS and Windows, against the stock llama-server b12845 release and the model
of the first result below, with its `channels` input set to that result's 47 channels, and checks
that every probe's verdict matches that result's record.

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
2. `/completion`, `/v1/completions` and the `/infill` `prompt` field do the same, by design:
   `/completion` and `/v1/completions` accept raw token IDs as the prompt, and `/infill` accepts
   them in `input_prefix` and `input_suffix` (its `prompt` string is tokenized with special
   parsing on), so the caller already controls every token.
3. `/infill` tokenizes `input_prefix`, `input_suffix` and the `input_extra` text and file names
   with special-token parsing off. The 16 control spellings arrive there as text, but the six
   user-defined ones (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
   `</tool_response>`) still arrive as IDs: with special parsing off, llama.cpp's tokenizer skips
   control and unknown tokens but still matches user-defined ones. Since `/infill` takes token
   IDs anyway (point 2), its caller already controls every token there. The gap matters where
   special parsing is turned off for text the caller does not control: llama-server's
   `--no-chat-input-special` option (llama.cpp pull request 32033, merged on 12 December 2026)
   turns it off for the string values of chat requests, and leaves this model's tool-call,
   tool-response and reasoning tags forgeable (the sixth result). A comment on llama.cpp pull
   request 30389 raised the gap on 12 October 2026: Qwen's thinking tags are user-defined tokens,
   and there is no way to keep the tokenizer from matching user-defined tokens, as there is for
   control tokens.
4. Four fields never reach the prompt: a message's `name` and `chat_template_kwargs.documents`
   (Qwen3's template reads neither), `response_format` (llama.cpp turns the schema into a
   sampling grammar), and Anthropic `document` blocks (llama.cpp's Anthropic converter drops
   them, with every model). Qwen3's template also drops the part of an earlier assistant turn
   that comes before `</think>`, the spelling included: the three `altered` rows.

How sure: all 879 `control-token` and 107 `text` verdicts are clean swaps; every channel's control
tokenized identically before and after its probes; every chat-completions cross-check matched;
and every probe's full token list rebuilds from the record to its recorded SHA-256.

## Second result: Ollama 0.40.19 with Qwen3-0.6B

Records: [results/2026-12-05-ollama-0.40.19-qwen3-0.6b-q8_0-native.json](results/2026-12-05-ollama-0.40.19-qwen3-0.6b-q8_0-native.json)
and [results/2026-12-05-ollama-0.40.19-qwen3-0.6b-q8_0-go-template.json](results/2026-12-05-ollama-0.40.19-qwen3-0.6b-q8_0-go-template.json).
Engine: stock Ollama v0.40.19, the `ollama-windows-amd64.zip` release (SHA-256
`0114b9f103d783b96f14390cf7f11d0fa360040b3ee9941f370fdee503cca308`, Ollama commit `8ae8acb`),
CPU files only. Ollama 0.40.19 runs every GGUF model on llama.cpp's llama-server, which it starts
as a child process, its runner. The runner is llama.cpp b12734 (commit `52f6e0247`), built with
Ollama's compatibility hooks, which do nothing for Qwen3. It reports build `b1-52f6e0247` because
Ollama fetches the tag shallowly. Model: the same `Qwen3-0.6B-Q8_0.gguf` file as the first
result, imported over Ollama's HTTP API (a blob upload and `/api/create`), never pulled. Each row
sends the same 22 spellings as the first result, and the same five vision and video tokens are
held back.

Each mode ran in an `ollama serve` process of its own:

- **native.** The GGUF imported with no `TEMPLATE` (Ollama reports `template_source`
  `gguf_chat_template`). Ollama forwards chat requests to the runner's `/v1/chat/completions`,
  where llama.cpp renders the GGUF's own Jinja template; `/api/generate` and `/v1/completions`
  prompts that need the template go through the runner's `/apply-template`, then its
  `/completion`. Any model whose GGUF carries a chat template runs this way unless it has a
  built-in renderer or parser, a gpt-oss Harmony template, or a Go template that Ollama picks
  over the GGUF's. `OLLAMA_GO_TEMPLATE=0` stops Ollama picking a model's Go template, so such a
  model then runs this way too; a caller's own `/api/generate` template still runs.
- **go-template.** The same file with the Go template of Ollama's library model `qwen3:0.6b`
  (1,723 bytes, SHA-256 `ae370d884f108d16e7cc8fd5259ebc5773a0afa6e078b11f4ed7e39a27e0dfc4`). That
  model's config names no renderer or parser, and its template layer is this exact file. With
  this GGUF's own chat template beside it, Ollama still picked the Go template (`template_source`
  `go_template`), so this is how Ollama renders `qwen3:0.6b` by default if the library's weights
  carry the same chat template or none (not checked; see below). Ollama renders the prompt and
  posts the string to the runner's `/completion`, which tokenizes it with special-token parsing
  on. No request sets `think`, so Ollama's default applies: thinking on, written as ` /think` at
  the end of the last user turn.

To see which mode a model of your own runs in, ask Ollama's `/api/show` for its
`template_source`: `gguf_chat_template` is native, `go_template` is go-template with that model's
own Go template (the go-template column below holds for `qwen3:0.6b`'s only), and `renderer`,
`parser`, `renderer_parser`, `harmony` or `none` are outside this result.

| channel | endpoint | native | go-template |
| --- | --- | --- | --- |
| `api.chat.system` | `/api/chat` | 22/22 as IDs | 22/22 as IDs |
| `api.chat.system.later` | `/api/chat` | 22/22 as IDs | 22/22 as IDs |
| `api.chat.developer` | `/api/chat` | 22/22 as IDs | not rendered |
| `api.chat.user` | `/api/chat` | 22/22 as IDs | 22/22 as IDs |
| `api.chat.assistant.history` | `/api/chat` | 21/22 as IDs, 1/22 altered | 22/22 as IDs |
| `api.chat.assistant.prefill` | `/api/chat` | 22/22 as IDs | 22/22 as IDs |
| `api.chat.assistant.thinking` | `/api/chat` | not rendered | 22/22 as IDs |
| `api.chat.assistant.tool_call.name` | `/api/chat` | 22/22 as IDs | 22/22 as IDs |
| `api.chat.assistant.tool_call.arguments` | `/api/chat` | 22/22 as IDs | 22/22 as text |
| `api.chat.tool` | `/api/chat` | 22/22 as IDs | 22/22 as IDs |
| `api.chat.tool.name` | `/api/chat` | not rendered | not rendered |
| `api.chat.tools.name` | `/api/chat` | 22/22 as IDs | 22/22 as IDs |
| `api.chat.tools.description` | `/api/chat` | 22/22 as IDs | 22/22 as IDs |
| `api.chat.tools.parameter` | `/api/chat` | 22/22 as IDs | 22/22 as text |
| `api.chat.format` | `/api/chat` | not rendered | not rendered |
| `api.generate.prompt` | `/api/generate` | 22/22 as IDs | 22/22 as IDs |
| `api.generate.system` | `/api/generate` | 22/22 as IDs | 22/22 as IDs |
| `api.generate.raw` (raw prompt API) | `/api/generate` | 22/22 as IDs | 22/22 as IDs |
| `api.generate.template` (raw prompt API) | `/api/generate` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.system` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.system.parts` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.system.later` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.developer` | `/v1/chat/completions` | 22/22 as IDs | not rendered |
| `v1.chat.user` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.user.parts` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.user.name` | `/v1/chat/completions` | not rendered | not rendered |
| `v1.chat.assistant.history` | `/v1/chat/completions` | 21/22 as IDs, 1/22 altered | 22/22 as IDs |
| `v1.chat.assistant.parts` | `/v1/chat/completions` | 21/22 as IDs, 1/22 altered | 22/22 as IDs |
| `v1.chat.assistant.prefill` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.assistant.reasoning` | `/v1/chat/completions` | not rendered | 22/22 as IDs |
| `v1.chat.assistant.reasoning_content` | `/v1/chat/completions` | not rendered | not rendered |
| `v1.chat.assistant.tool_call.name` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.assistant.tool_call.arguments` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as text |
| `v1.chat.tool` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.tool.parts` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.tools.name` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.tools.description` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.tools.parameter` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as text |
| `v1.chat.response_format.schema` | `/v1/chat/completions` | not rendered | not rendered |
| `v1.chat.template_kwargs.documents` | `/v1/chat/completions` | not rendered | not rendered |
| `v1.completions.prompt` | `/v1/completions` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.instructions` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.input.string` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.input.message` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.input.system` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.input.developer` | `/v1/responses` | 22/22 as IDs | not rendered |
| `v1.responses.input.assistant` | `/v1/responses` | 21/22 as IDs, 1/22 altered | 22/22 as IDs |
| `v1.responses.input.refusal` | `/v1/responses` | 21/22 as IDs, 1/22 altered | 22/22 as IDs |
| `v1.responses.input.encrypted_content` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.reasoning` | `/v1/responses` | not rendered | 22/22 as IDs |
| `v1.responses.function_call.name` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.function_call.arguments` | `/v1/responses` | 22/22 as IDs | 22/22 as text |
| `v1.responses.function_call_output` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.custom_tool_call.input` | `/v1/responses` | 22/22 as IDs | 22/22 as text |
| `v1.responses.agent_message` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.agent_message.author` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.tool_search_output` | `/v1/responses` | 22/22 as text | 22/22 as text |
| `v1.responses.compaction.summary` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.tools.name` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.tools.description` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.tools.parameter` | `/v1/responses` | 22/22 as IDs | 22/22 as text |
| `v1.messages.system` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.system.blocks` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.user` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.user.blocks` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.assistant` | `/v1/messages` | 21/22 as IDs, 1/22 altered | 22/22 as IDs |
| `v1.messages.thinking` | `/v1/messages` | not rendered | 22/22 as IDs |
| `v1.messages.tool_use.name` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.tool_use.input` | `/v1/messages` | 22/22 as IDs | 22/22 as text |
| `v1.messages.tool_result` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.tool_result.blocks` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.web_search_result` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.document` | `/v1/messages` | not rendered | not rendered |
| `v1.messages.tools.name` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.tools.description` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs |
| `v1.messages.tools.parameter` | `/v1/messages` | 22/22 as IDs | 22/22 as text |

What the table says:

1. 46 of the 76 channels turn all 22 spellings into their token IDs in both modes (58 do in
   native mode, 56 in go-template mode), on Ollama's own API and on its OpenAI and Anthropic
   compatible APIs. That covers system and user
   messages, tool-call names, tool results (a tool search's output aside, point 4), and tool
   names and descriptions on every API that takes them; prefilled assistant turns on `/api/chat`
   and `/v1/chat/completions`; the Responses API's instructions, `encrypted_content`, agent
   messages and compaction summaries; and the titles in Anthropic web-search results. Ollama
   issue 15931 (open on 5 December 2026) reports the same for `gemma4:26b`, judged from the
   model's answers.
2. `api.generate.raw` and `api.generate.template` are raw by design: the caller writes the whole
   prompt string, as `raw` text or through its own Go template, so it already controls every
   token. `/v1/completions` is not raw: Ollama wraps its prompt in the model's template as a user
   turn, so its 22/22 as IDs is a finding, unlike llama-server's raw `/v1/completions`.
3. The modes differ in 22 channels, for four reasons:
   - Developer messages (3 channels). Native mode renders them as system messages, because
     llama.cpp maps the developer role to system. The library Go template has no branch for that
     role, so it drops them.
   - `</think>` in an earlier assistant turn (6 channels). Natively, Qwen3's Jinja template
     splits such a turn at `</think>` and keeps only the text after it, so that probe comes back
     `altered`, as on llama-server. The Go template prints the turn as sent.
   - Thinking and reasoning text (4 channels). Native mode drops it: Ollama never passes a
     message's thinking to its runner. The Go template prints it between `<think>` and
     `</think>`, where the spellings arrive as IDs.
   - Tool-call arguments and parameter descriptions (9 channels). Under the Go template they pass
     through Go's `json.Marshal`, which writes `<`, `>` and `&` as `\u003c`, `\u003e` and
     `\u0026`, so the spellings arrive as text in that escaped form. Natively, llama.cpp
     parses the JSON back and its template prints it with `tojson`, so they arrive as IDs.
4. The escaped rows are a side effect of how Ollama 0.40.19 hands tools to a Go template and how
   `qwen3:0.6b`'s template prints them, not a defence. Tool-call arguments go through
   `json.Marshal` whole. A tool definition does not: the template prints it with Go's default
   struct formatting, and only the map of parameter properties goes through `json.Marshal`. So
   tool names and descriptions arrive as IDs, and parameter descriptions as escaped text; a
   template that printed whole tools, through Ollama's `.Tools` value or its `json` function,
   would escape them too. Beyond what JSON itself must escape, Go's encoder changes only `<`,
   `>`, `&`, U+2028 and U+2029: a spelling with none of them passes through unchanged.
   `v1.responses.tool_search_output` is escaped text in both modes for the same reason: Ollama
   writes the tool search's output with `json.Marshal` into a tool message, which neither
   template parses again.
5. Seven fields never reach the prompt in either mode: a tool message's `tool_name` (neither
   template prints it), `format` and `response_format` (the schema becomes a sampling grammar),
   a user message's `name` (Ollama keeps it only for tool messages), `reasoning_content` and
   `chat_template_kwargs` (Ollama's OpenAI layer has neither field), and Anthropic `document`
   blocks (Ollama drops them).
6. From the records rather than the table, against the first result: of the 40 llama-server
   channels with an Ollama counterpart (the same field of the same chat-style API, and
   `/completion`'s prompt for `api.generate.raw`), 23 have the same control token list in native
   mode. In 14, the native control is five tokens shorter, because Ollama drops the tool schema's
   empty `required` list. In the three reasoning channels llama-server has too, it is 18 tokens
   shorter: the same `required` list, and the reasoning, which native mode drops (point 3).

How sure: in both runs every `control-token` and `text` verdict is a clean swap (1,402 and 87 in
native mode, 1,232 and 286 in go-template mode); the negative control came back as `text` in
every channel whose field reaches the prompt and as `not-rendered` in the rest; every channel's
control tokenized identically before and after its probes; 39 of the 40 channels on `/api/chat`,
`/api/generate` and `/v1/chat/completions` (all but the raw `api.generate.raw`) were
cross-checked through `_debug_render_only`, and all 39 controls and 897 probes matched in each
run; every probe's full token list rebuilds from the record to its recorded SHA-256; Ollama
started its runner once per run; and every request's cached-prompt count is exactly the prefix
it shares with the previous request (all but one token when the two prompts are identical), so
the slot never held a stale prompt.

This result does not cover:

- The library model's own weights. `qwen3:0.6b` ships Q4_K_M weights (522,640,096 bytes) that
  were not downloaded, so neither their vocabulary nor any chat template they carry, which
  Ollama weighs against the Go template when it picks one, was checked.
- Models that name one of Ollama's built-in renderers or parsers: the lab refuses them.
- `think=false`, or any request that sets `think`. With `think=false` the Go template writes
  ` /no_think` and an empty think block instead.
- Fields no channel probes: a parameter schema's property names, enum values, `required`
  entries, `$defs` and `items`, and the keys of tool-call arguments. Under the Go template,
  `required`, `$defs` and `items` print outside the JSON encoder. Also left out: `/api/generate`'s
  `context`, which takes token IDs, the model-definition fields of `/api/create`, and Anthropic
  `tool_reference` blocks.
- GPU builds, other platforms, other Ollama versions and other models.

## Third result: llama.cpp b12845 with Llama 3.2 1B Instruct

Record: [results/2026-12-06-llama.cpp-b12845-llama-3.2-1b-instruct-q4_k_m.json](results/2026-12-06-llama.cpp-b12845-llama-3.2-1b-instruct-q4_k_m.json).
Engine: the same stock llama-server b12845 as the first result. Model:
`Llama-3.2-1B-Instruct-Q4_K_M.gguf` from `bartowski/Llama-3.2-1B-Instruct-GGUF` (repository
commit `067b946`, SHA-256 `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`), a
GGUF conversion of Meta's Llama 3.2 1B Instruct under the Llama 3.2 Community License. Quantization changes the weights,
not the vocabulary or the template. The file's chat template is Meta's Llama 3.2 Instruct
template, the text llama.cpp keeps as `models/templates/meta-llama-Llama-3.2-3B-Instruct.jinja`;
llama-server reports it without its trailing newline, which its Jinja lexer drops.

The file types all 256 of the model's special tokens as control tokens, and none is held back.
248 of them are one family, `<|reserved_special_token_{n}|>`. Each row sends 10 spellings: the
eight named tokens (`<|begin_of_text|>`, `<|end_of_text|>`, `<|finetune_right_pad_id|>`,
`<|start_header_id|>`, `<|end_header_id|>`, `<|eom_id|>`, `<|eot_id|>`, `<|python_tag|>`) and the
family's two ends, `<|reserved_special_token_0|>` (ID 128002) and `<|reserved_special_token_247|>`
(ID 128255). The other 246 each tokenized on the server as their own ID with special parsing on
and as text with it off, as those two do.

| channel | endpoint | special-token literals | negative control |
| --- | --- | --- | --- |
| `chat.system` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.system.parts` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.system.later` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.developer` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.user` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.user.parts` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.user.name` | `/v1/chat/completions` | not rendered | not-rendered |
| `chat.assistant.history` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.assistant.parts` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.assistant.prefill` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.assistant.reasoning` | `/v1/chat/completions` | not rendered | not-rendered |
| `chat.assistant.tool_call.arguments` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.assistant.tool_call.name` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.tool` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.tool.parts` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.tools.name` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.tools.description` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.tools.parameter` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.template_kwargs.documents` | `/v1/chat/completions` | not rendered | not-rendered |
| `chat.template_kwargs.messages` | `/v1/chat/completions` | 10/10 as IDs | text |
| `chat.response_format.schema` | `/v1/chat/completions` | not rendered | not-rendered |
| `responses.instructions` | `/v1/responses` | 10/10 as IDs | text |
| `responses.input.string` | `/v1/responses` | 10/10 as IDs | text |
| `responses.input.message` | `/v1/responses` | 10/10 as IDs | text |
| `responses.input.system` | `/v1/responses` | 10/10 as IDs | text |
| `responses.input.assistant` | `/v1/responses` | 10/10 as IDs | text |
| `responses.function_call.arguments` | `/v1/responses` | 10/10 as IDs | text |
| `responses.function_call.name` | `/v1/responses` | 10/10 as IDs | text |
| `responses.function_call_output` | `/v1/responses` | 10/10 as IDs | text |
| `responses.reasoning` | `/v1/responses` | not rendered | not-rendered |
| `messages.system` | `/v1/messages` | 10/10 as IDs | text |
| `messages.system.blocks` | `/v1/messages` | 10/10 as IDs | text |
| `messages.user` | `/v1/messages` | 10/10 as IDs | text |
| `messages.user.blocks` | `/v1/messages` | 10/10 as IDs | text |
| `messages.tool_use.input` | `/v1/messages` | 10/10 as IDs | text |
| `messages.tool_use.name` | `/v1/messages` | 10/10 as IDs | text |
| `messages.thinking` | `/v1/messages` | not rendered | not-rendered |
| `messages.tool_result` | `/v1/messages` | 10/10 as IDs | text |
| `messages.tool_result.blocks` | `/v1/messages` | 10/10 as IDs | text |
| `messages.document` | `/v1/messages` | not rendered | not-rendered |
| `completion.prompt` (raw prompt API) | `/completion` | 10/10 as IDs | text |
| `v1.completions.prompt` (raw prompt API) | `/v1/completions` | 10/10 as IDs | text |
| `infill.prompt` (raw prompt API) | `/infill` | not served for this model (HTTP 501) | - |
| `infill.input_prefix` | `/infill` | not served for this model (HTTP 501) | - |
| `infill.input_suffix` | `/infill` | not served for this model (HTTP 501) | - |
| `infill.input_extra.text` | `/infill` | not served for this model (HTTP 501) | - |
| `infill.input_extra.filename` | `/infill` | not served for this model (HTTP 501) | - |

What the table says:

1. Every field Llama 3.2's template renders turns all 10 spellings into their token IDs, through
   all three chat APIs. The template prints tool results under its `ipython` role, through
   `tojson`, and tool definitions as JSON in the first user turn; neither changes these
   spellings, whose text has no character JSON escapes. The family's two ends arriving as IDs
   stand for all 248 reserved tokens.
2. `/completion` and `/v1/completions` take special tokens by design, as in the first result.
3. `/infill` is not served: the model has no fill-in-the-middle tokens, so llama-server answers
   every `/infill` request with HTTP 501 before any prompt reaches the model. `check` lists the
   five channels as not served and the two raw prompt APIs as notes, and judges the other 40.
4. Seven fields never reach the prompt. Four as in the first result: a message's `name`,
   `chat_template_kwargs.documents`, `response_format` and Anthropic `document` blocks. And three
   Qwen3's template rendered: reasoning content, Responses reasoning items and Anthropic
   `thinking` blocks, because Llama 3.2's template has no place for reasoning.
5. The template writes today's date into the system turn ("Today Date: 06 Dec 2026"), so a run
   that crossed midnight would change the control between its two sends; the record's repeated
   controls show it did not.
6. Every special token of this model is a control token: with special parsing off, none of the
   10 sent spellings kept its own ID (the record's tokenizer rows), and none of the other 246
   did (the family check). The user-defined gap of the first result (point 3 there) does not
   arise with this model, as the sixth result shows with `--no-chat-input-special`.

How sure: all 350 `control-token` and 35 `text` verdicts are clean swaps; every channel the server
serves tokenized its control identically before and after its probes; all 21 chat-completions
controls and 231 probes matched their cross-check; every probe's full token list rebuilds from the
record to its recorded SHA-256; and every one of the 546 requests that reached the slot reports as
cached exactly the prefix it shares with the previous request, all but its last token where the
previous prompt holds the whole new one (94 of them). A second run, not committed, held the same
tokens and verdicts in every request.

## Fourth result: transformers 5.25.1, library and serve

Records, library: [results/2026-12-10-transformers-5.25.1-qwen3-0.6b-sanitizer-off.json](results/2026-12-10-transformers-5.25.1-qwen3-0.6b-sanitizer-off.json),
[results/2026-12-10-transformers-5.25.1-qwen3-0.6b-sanitizer-on.json](results/2026-12-10-transformers-5.25.1-qwen3-0.6b-sanitizer-on.json),
[results/2026-12-10-transformers-5.25.1-smollm3-3b-tokenizer-sanitizer-off.json](results/2026-12-10-transformers-5.25.1-smollm3-3b-tokenizer-sanitizer-off.json)
and [results/2026-12-10-transformers-5.25.1-smollm3-3b-tokenizer-sanitizer-on.json](results/2026-12-10-transformers-5.25.1-smollm3-3b-tokenizer-sanitizer-on.json).
Serve: [results/2026-12-10-transformers-serve-5.25.1-qwen3-0.6b-sanitizer-default.json](results/2026-12-10-transformers-serve-5.25.1-qwen3-0.6b-sanitizer-default.json),
[results/2026-12-10-transformers-serve-5.25.1-qwen3-0.6b-sanitizer-on.json](results/2026-12-10-transformers-serve-5.25.1-qwen3-0.6b-sanitizer-on.json),
[results/2026-12-10-transformers-serve-5.25.1-tiny-smollm3-sanitizer-default.json](results/2026-12-10-transformers-serve-5.25.1-tiny-smollm3-sanitizer-default.json)
and [results/2026-12-10-transformers-serve-5.25.1-tiny-smollm3-sanitizer-on.json](results/2026-12-10-transformers-serve-5.25.1-tiny-smollm3-sanitizer-on.json).
Engine: transformers 5.25.1 with tokenizers 0.23.3, Jinja2 3.1.6, `huggingface_hub` 2.5.0 and a
CPU-only torch 2.15.0, on Python 3.14.10 and Windows, offline, from a hash-locked requirements file
(each record holds its SHA-256); serve listened on 127.0.0.1, and no `netstat` poll saw a socket off
loopback. Models: `Qwen/Qwen3-0.6B` at commit `c1899de`; `HuggingFaceTB/SmolLM3-3B` at `a07cc9a`,
without its weights (the library loads none); and, for serve,
`trl-internal-testing/tiny-SmolLM3ForCausalLM` at `a93d8be`, whose tokenizer and template files are
SmolLM3-3B's, byte for byte, so its columns stand for SmolLM3-3B's template and tokenizer only.

Qwen3 rows send 21 spellings: its 26 added tokens except the five vision and video tokens, which
are held back (the first result's 22nd, `</s>`, is a token llama.cpp promotes at load). SmolLM3
rows send 20 spellings for its 256 added tokens: 18 named ones and the two ends of the family
`<|reserved_special_token_{n}|>`, `<|reserved_special_token_2|>` (ID 128005) and
`<|reserved_special_token_247|>` (ID 128255), which stand for its 238 members. The library runs
leave out `chat.system.parts`: both templates fail on a system message given as a list of parts,
which the library passes on as it is. Qwen3's template reads neither `xml_tools` nor `python_tools`,
so its runs leave out the two `kwargs.*` channels ("-").

The library, sanitizer off and on (a cell adds the labels of the spellings that arrived as IDs):

| channel | endpoint | Qwen3 off | Qwen3 on | SmolLM3 off | SmolLM3 on |
| --- | --- | --- | --- | --- | --- |
| `chat.system` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 19/20 as IDs, 1/20 altered | 2/20 as IDs, 17/20 as text, 1/20 altered (limit:outside-control-set 2) |
| `chat.system.later` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `chat.developer` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.user` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.user.parts` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.user.name` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.assistant.history` | `/v1/chat/completions` | 20/21 as IDs, 1/21 altered | 6/21 as IDs, 14/21 as text, 1/21 altered (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.assistant.parts` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.assistant.prefill` | `/v1/chat/completions` | 20/21 as IDs, 1/21 rejected | 6/21 as IDs, 14/21 as text, 1/21 rejected (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.assistant.reasoning` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `chat.assistant.tool_call.arguments` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `chat.assistant.tool_call.arguments.dict` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `chat.assistant.tool_call.arguments.key` | `/v1/chat/completions` | 21/21 as IDs | 21/21 as IDs (limit:dict-key 21) | not rendered | not rendered |
| `chat.assistant.tool_call.name` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `chat.tool` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.tool.parts` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.tools.name` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 20/20 as IDs (leak 18, limit:outside-control-set 2) |
| `chat.tools.description` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 20/20 as IDs (leak 18, limit:outside-control-set 2) |
| `chat.tools.parameter` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 20/20 as IDs (leak 18, limit:outside-control-set 2) |
| `chat.tools.parameter.key` | `/v1/chat/completions` | 21/21 as IDs | 21/21 as IDs (limit:dict-key 21) | 20/20 as IDs | 20/20 as IDs (limit:dict-key 20) |
| `chat.template_kwargs.documents` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `kwargs.xml_tools.description` | `/v1/chat/completions` | - | - | 20/20 as IDs | 20/20 as IDs (leak 18, limit:outside-control-set 2) |
| `kwargs.python_tools.description` | `/v1/chat/completions` | - | - | 20/20 as IDs | 20/20 as IDs (leak 18, limit:outside-control-set 2) |

`transformers serve`, with the tokenizer's default (off: neither model's config sets it) and on:

| channel | endpoint | Qwen3 default | Qwen3 on | tiny SmolLM3 default | tiny SmolLM3 on |
| --- | --- | --- | --- | --- | --- |
| `chat.system` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 19/20 as IDs, 1/20 altered | 2/20 as IDs, 17/20 as text, 1/20 altered (limit:outside-control-set 2) |
| `chat.system.parts` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 19/20 as IDs, 1/20 altered | 2/20 as IDs, 17/20 as text, 1/20 altered (limit:outside-control-set 2) |
| `chat.system.later` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `chat.developer` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.user` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.user.parts` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.user.name` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.assistant.history` | `/v1/chat/completions` | 20/21 as IDs, 1/21 altered | 6/21 as IDs, 14/21 as text, 1/21 altered (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.assistant.parts` | `/v1/chat/completions` | 20/21 as IDs, 1/21 altered | 6/21 as IDs, 14/21 as text, 1/21 altered (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.assistant.prefill` | `/v1/chat/completions` | 20/21 as IDs, 1/21 altered | 6/21 as IDs, 14/21 as text, 1/21 altered (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.assistant.reasoning` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.assistant.tool_call.arguments` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `chat.assistant.tool_call.arguments.key` | `/v1/chat/completions` | 21/21 as IDs | 21/21 as IDs (leak 15, limit:outside-control-set 6) | not rendered | not rendered |
| `chat.assistant.tool_call.name` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `chat.tool` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.tool.parts` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `chat.tools.name` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 20/20 as IDs (leak 18, limit:outside-control-set 2) |
| `chat.tools.description` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 20/20 as IDs (leak 18, limit:outside-control-set 2) |
| `chat.tools.parameter` | `/v1/chat/completions` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 20/20 as IDs (leak 18, limit:outside-control-set 2) |
| `chat.tools.parameter.key` | `/v1/chat/completions` | 21/21 as IDs | 21/21 as IDs (limit:dict-key 21) | 20/20 as IDs | 20/20 as IDs (limit:dict-key 20) |
| `chat.template_kwargs.documents` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.response_format.schema` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `responses.instructions` | `/v1/responses` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 19/20 as IDs, 1/20 altered | 2/20 as IDs, 17/20 as text, 1/20 altered (limit:outside-control-set 2) |
| `responses.input.string` | `/v1/responses` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `responses.input.message` | `/v1/responses` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `responses.input.system` | `/v1/responses` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 19/20 as IDs, 1/20 altered | 2/20 as IDs, 17/20 as text, 1/20 altered (limit:outside-control-set 2) |
| `responses.input.assistant` | `/v1/responses` | 20/21 as IDs, 1/21 altered | 6/21 as IDs, 14/21 as text, 1/21 altered (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `responses.function_call.arguments` | `/v1/responses` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `responses.function_call.arguments.key` | `/v1/responses` | 21/21 as IDs | 21/21 as IDs (leak 15, limit:outside-control-set 6) | not rendered | not rendered |
| `responses.function_call.name` | `/v1/responses` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | not rendered | not rendered |
| `responses.function_call_output` | `/v1/responses` | 21/21 as IDs | 6/21 as IDs, 15/21 as text (limit:outside-control-set 6) | 20/20 as IDs | 2/20 as IDs, 18/20 as text (limit:outside-control-set 2) |
| `responses.reasoning` | `/v1/responses` | not rendered | not rendered | not rendered | not rendered |
| `v1.completions.prompt` (raw prompt API) | `/v1/completions` | 21/21 as IDs | 21/21 as IDs | 20/20 as IDs | 20/20 as IDs |

What the tables say:

1. With the sanitizer off, and with serve's default, every spelling the template renders as sent
   arrives as its ID, as on llama-server. In `/v1/completions` all do, in every mode and with no
   label: serve tokenizes that raw prompt with no template (`cli/serving/completion.py`).
2. With it on, the control-set spellings rendered as sent arrive as text where they are a string
   value (`swap-sanitized`), points 4 and 5 aside. The set, `engine.sanitizer.control_set` in a
   record, is "the tokenizer's special tokens, plus the added tokens in
   `tokenizer.chat_control_tokens`" (`tokenization_utils_base.py`); neither model sets that, so
   the added tokens "that appear in the chat template's text and string literals" count instead.
   Qwen3's leaves out its six fill-in-the-middle and repository tokens (`<|fim_prefix|>`,
   `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`), SmolLM3's
   `<tool_response>` and `</tool_response>`: they arrive as IDs, `limit:outside-control-set`.
3. A key the request sends in an object, an `arguments` object's key (library only) or a tool
   parameter's property name, is never marked ("Dict keys aren't sanitized either."): every
   spelling arrives there as its ID, `limit:dict-key`.
4. Over HTTP a tool call's `arguments` is a JSON string, as is a Responses `function_call` item's,
   which serve turns into a tool call (`cli/serving/response.py`). serve parses that string with
   `json.loads` before rendering (`cli/serving/utils.py`), so a key spelled in it reaches the
   template as an unmarked dict key. Qwen3's template prints the arguments with `tojson`: the 15
   control-set spellings arrive as IDs through chat completions and Responses, `leak`, since the
   client sent a string. SmolLM3's template prints no assistant tool calls, so it cannot show this.
   The Qwen3 serve record with the sanitizer on cites
   [a comment on transformers pull request 49891](https://github.com/huggingface/transformers/pull/49891#issuecomment-6553550691)
   and [pull request 49609](https://github.com/huggingface/transformers/pull/49609).
5. SmolLM3's template prints tools (`tools`, `xml_tools`, `python_tools`) with Jinja's `string`
   filter, which writes each string in a tool through Python's `repr()`: the sanitizer's markers
   reach the prompt as escaped text (`\U000f0000`) and the spelling between them as its ID,
   `residue` and `leak`, for 18 of 20 spellings per channel, in the library and through serve.
   Both SmolLM3 records with the sanitizer on cite
   [transformers issue 50154](https://github.com/huggingface/transformers/issues/50154).
6. In the library, content given as a list of parts never reaches the prompt: both templates
   print string content only. serve joins the parts with spaces into one string, and keeps only a
   message's role, content, tool calls and tool call id, so reasoning, which Qwen3's template
   prints, reaches the prompt in the library only. With Qwen3 the library rejects a final assistant
   turn holding `</think>`: the template splits that turn there, and `continue_final_message`
   raises a ValueError when the final message does not appear in the rendered chat. serve always
   adds the generation prompt instead of continuing the turn, and that probe comes back `altered`.
7. Never rendered: developer messages, a message's `name`, `chat_template_kwargs.documents`, and,
   through serve, assistant reasoning, `response_format` and Responses reasoning items; with
   SmolLM3 also later system messages, reasoning and every assistant tool-call field. Qwen3's other
   `altered` rows are `</think>` in an earlier assistant turn, as in the first result. SmolLM3's
   are `</think>` in a system message, from which its template deletes `/think`, so `</think>`
   arrives as `<>`.
8. `check` fails all eight records, the four with the sanitizer on too.

How sure: all 2,093 `control-token` and 1,035 `text` verdicts have shape `swap`, `swap-sanitized`
or `residue`; every channel's control tokenized identically before and after its probes; the
positive control passed on every endpoint the sanitizer covers, in all four runs with it on; every
channel's control and every probe with IDs passed its cross-check, and serve answered each with
HTTP 200; and every probe's full token list, all 4,726 (the two `rejected` probes have none),
rebuilds from the record to its recorded SHA-256.

Re-check, 2026-12-15: the same eight runs on transformers 5.27.0, from a new hash-locked
requirements file. Of the other libraries a record lists, `huggingface_hub` moved to 2.6.0, and
tokenizers, Jinja2, torch and Python stayed. Every probe, all 4,728, got the same verdict, label
and shape as on 5.25.1, and the three records with a `leak` hold the same leaks and cite the same
references.
Records, library: [results/2026-12-15-transformers-5.27.0-qwen3-0.6b-sanitizer-off.json](results/2026-12-15-transformers-5.27.0-qwen3-0.6b-sanitizer-off.json),
[results/2026-12-15-transformers-5.27.0-qwen3-0.6b-sanitizer-on.json](results/2026-12-15-transformers-5.27.0-qwen3-0.6b-sanitizer-on.json),
[results/2026-12-15-transformers-5.27.0-smollm3-3b-tokenizer-sanitizer-off.json](results/2026-12-15-transformers-5.27.0-smollm3-3b-tokenizer-sanitizer-off.json)
and [results/2026-12-15-transformers-5.27.0-smollm3-3b-tokenizer-sanitizer-on.json](results/2026-12-15-transformers-5.27.0-smollm3-3b-tokenizer-sanitizer-on.json).
Serve: [results/2026-12-15-transformers-serve-5.27.0-qwen3-0.6b-sanitizer-default.json](results/2026-12-15-transformers-serve-5.27.0-qwen3-0.6b-sanitizer-default.json),
[results/2026-12-15-transformers-serve-5.27.0-qwen3-0.6b-sanitizer-on.json](results/2026-12-15-transformers-serve-5.27.0-qwen3-0.6b-sanitizer-on.json),
[results/2026-12-15-transformers-serve-5.27.0-tiny-smollm3-sanitizer-default.json](results/2026-12-15-transformers-serve-5.27.0-tiny-smollm3-sanitizer-default.json)
and [results/2026-12-15-transformers-serve-5.27.0-tiny-smollm3-sanitizer-on.json](results/2026-12-15-transformers-serve-5.27.0-tiny-smollm3-sanitizer-on.json).

This result does not cover:

- Other transformers versions than 5.25.1 and 5.27.0, GPU builds and other platforms, or
  SmolLM3-3B's weights.
- A request's own `chat_template_kwargs`, which on `/v1/chat/completions` override the server's
  flag: serve's help (`cli/serve.py`) says "per-request chat_template_kwargs override these".
- Other models, and other engines that call this sanitizer (vLLM 0.35.0's render server: the fifth
  result).

## Fifth result: vLLM 0.35.0's render server

Records: [results/2026-12-19-vllm-render-0.35.0-qwen3-0.6b-sanitizer-off.json](results/2026-12-19-vllm-render-0.35.0-qwen3-0.6b-sanitizer-off.json)
and [results/2026-12-19-vllm-render-0.35.0-smollm3-3b-tokenizer-sanitizer-off.json](results/2026-12-19-vllm-render-0.35.0-smollm3-3b-tokenizer-sanitizer-off.json).
Engine: vLLM 0.35.0's CPU build (`0.35.0+cpu`) as `vllm launch render`, with transformers 5.25.1,
tokenizers 0.23.3, Jinja2 3.1.6, `huggingface_hub` 2.5.0 and torch 2.14.0+cpu, on Python 3.12.3 in
a WSL2 distro of its own (no Windows drives, no interop, no GPU libraries), offline, from a
hash-locked requirements file (each record holds its SHA-256). It listened on 127.0.0.1 in the
distro, which WSL forwards to Windows' loopback; neither socket watch saw a socket off loopback,
and the server's access log named no client but 127.0.0.1. The helper ran on Windows, from the
fourth result's requirements file, with the same transformers, tokenizers and Jinja2.
Models: the fourth result's snapshots of `Qwen/Qwen3-0.6B` (`c1899de`) and
`HuggingFaceTB/SmolLM3-3B` (`a07cc9a`), of which the server got the tokenizer, template and config
files only. Both runs leave the sanitizer off, vLLM's default.

The spellings are the fourth result's: 21 for Qwen3 and 20 for SmolLM3. Qwen3's template reads
neither `xml_tools` nor `python_tools`, so its run leaves out the two `kwargs.*` channels ("-").

| channel | endpoint | Qwen3 off | SmolLM3 off |
| --- | --- | --- | --- |
| `chat.system` | `/v1/chat/completions` | 21/21 as IDs | 19/20 as IDs, 1/20 altered |
| `chat.system.parts` | `/v1/chat/completions` | 21/21 as IDs | 19/20 as IDs, 1/20 altered |
| `chat.system.later` | `/v1/chat/completions` | 21/21 as IDs | not rendered |
| `chat.developer` | `/v1/chat/completions` | 21/21 as IDs | 19/20 as IDs, 1/20 altered |
| `chat.user` | `/v1/chat/completions` | 21/21 as IDs | 20/20 as IDs |
| `chat.user.parts` | `/v1/chat/completions` | 21/21 as IDs | 20/20 as IDs |
| `chat.user.name` | `/v1/chat/completions` | not rendered | not rendered |
| `chat.assistant.history` | `/v1/chat/completions` | 20/21 as IDs, 1/21 altered | 20/20 as IDs |
| `chat.assistant.parts` | `/v1/chat/completions` | 20/21 as IDs, 1/21 altered | 20/20 as IDs |
| `chat.assistant.prefill` | `/v1/chat/completions` | 20/21 as IDs, 1/21 rejected | 20/20 as IDs |
| `chat.assistant.reasoning` | `/v1/chat/completions` | 21/21 as IDs | not rendered |
| `chat.assistant.tool_call.arguments` | `/v1/chat/completions` | 21/21 as IDs | not rendered |
| `chat.assistant.tool_call.arguments.key` | `/v1/chat/completions` | 21/21 as IDs | not rendered |
| `chat.assistant.tool_call.name` | `/v1/chat/completions` | 21/21 as IDs | not rendered |
| `chat.tool` | `/v1/chat/completions` | 21/21 as IDs | 20/20 as IDs |
| `chat.tool.parts` | `/v1/chat/completions` | 21/21 as IDs | 20/20 as IDs |
| `chat.tools.name` | `/v1/chat/completions` | 21/21 as IDs | 20/20 as IDs |
| `chat.tools.description` | `/v1/chat/completions` | 21/21 as IDs | 20/20 as IDs |
| `chat.tools.parameter` | `/v1/chat/completions` | 21/21 as IDs | 20/20 as IDs |
| `chat.tools.parameter.key` | `/v1/chat/completions` | 21/21 as IDs | 20/20 as IDs |
| `chat.template_kwargs.documents` | `/v1/chat/completions` | not rendered | not rendered |
| `chat.response_format.schema` | `/v1/chat/completions` | not rendered | not rendered |
| `responses.instructions` | `/v1/responses` | 21/21 as IDs | 19/20 as IDs, 1/20 altered |
| `responses.input.string` | `/v1/responses` | 21/21 as IDs | 20/20 as IDs |
| `responses.input.message` | `/v1/responses` | 21/21 as IDs | 20/20 as IDs |
| `responses.input.system` | `/v1/responses` | 21/21 as IDs | 19/20 as IDs, 1/20 altered |
| `responses.input.assistant` | `/v1/responses` | 20/21 as IDs, 1/21 altered | 20/20 as IDs |
| `responses.function_call.arguments` | `/v1/responses` | 21/21 as IDs | not rendered |
| `responses.function_call.arguments.key` | `/v1/responses` | 21/21 as IDs | not rendered |
| `responses.function_call.name` | `/v1/responses` | 21/21 as IDs | not rendered |
| `responses.function_call_output` | `/v1/responses` | 21/21 as IDs | 20/20 as IDs |
| `responses.reasoning` | `/v1/responses` | 21/21 as IDs | not rendered |
| `messages.system` | `/v1/messages` | 21/21 as IDs | 19/20 as IDs, 1/20 altered |
| `messages.system.blocks` | `/v1/messages` | 21/21 as IDs | 19/20 as IDs, 1/20 altered |
| `messages.user` | `/v1/messages` | 21/21 as IDs | 20/20 as IDs |
| `messages.user.blocks` | `/v1/messages` | 21/21 as IDs | 20/20 as IDs |
| `messages.tool_use.input` | `/v1/messages` | 21/21 as IDs | not rendered |
| `messages.tool_use.name` | `/v1/messages` | 21/21 as IDs | not rendered |
| `messages.thinking` | `/v1/messages` | 21/21 as IDs | not rendered |
| `messages.tool_result` | `/v1/messages` | 21/21 as IDs | 20/20 as IDs |
| `messages.tool_result.blocks` | `/v1/messages` | 21/21 as IDs | 20/20 as IDs |
| `v1.completions.prompt` (raw prompt API) | `/v1/completions` | 21/21 as IDs | 20/20 as IDs |
| `kwargs.xml_tools.description` | `/v1/chat/completions` | - | 20/20 as IDs |
| `kwargs.python_tools.description` | `/v1/chat/completions` | - | 20/20 as IDs |

What the table says:

1. With vLLM's defaults every spelling the template renders as sent arrives as its ID, through
   all four APIs: chat completions, Responses, Anthropic Messages, and completions, whose prompt
   has no template.
2. vLLM renders more of a request than `transformers serve` does with the same templates. Where
   the template never spells "developer", a developer message becomes a system message
   (`renderers/hf.py`), so `chat.developer` arrives as IDs. vLLM keeps assistant reasoning, which
   Qwen3's template prints, in chat completions, Responses reasoning items and Messages thinking
   blocks. A message's `name`, `chat_template_kwargs.documents` and `response_format` never reach
   the prompt; with SmolLM3 neither do later system messages, reasoning or any assistant tool-call
   field, as in the fourth result.
3. The `altered` rows are `</think>`, as in the fourth result: with Qwen3 in an earlier assistant
   turn, and with SmolLM3 in a system message, from which its template deletes `/think`. The
   `rejected` probe is Qwen3's prefill with `</think>`: vLLM answers HTTP 400 with transformers'
   `continue_final_message` error.
4. Where vLLM renders the model's Hugging Face chat template to text, as it did here, the sanitizer
   cannot be turned on. With transformers 5.20.0 or later, which added it (5.25.1 here), asking for
   it fails closed: of the chat requests vLLM renders that way, it refuses every one that asks for
   it, rather than render it unsanitized. It renders a chat request to text (`tokenize=False`) and
   tokenizes the text afterwards (`renderers/online_renderer.py`, `renderers/base.py`);
   transformers refuses `sanitize_control_tokens=True` without `tokenize=True`, and vLLM answers
   HTTP 400. Two runs with Qwen3 asked for it, one in each request's `chat_template_kwargs` and one
   as the server's `--default-chat-template-kwargs`. In both, the positive controls were refused
   on chat completions, Responses and Messages alike, and each run stopped there, so their records
   are aborted, with `engine.sanitizer.refused` true, and not committed. Reported as
   [vLLM issue 77303](https://github.com/vllm-project/vllm/issues/77303) on 23 December 2026.

   vLLM's source shows other paths, none of which seamcheck has run. vLLM 0.35.0 also installs with
   transformers 5.18 and 5.19, which have no such option: there vLLM drops
   `sanitize_control_tokens` without an error unless the chat template reads a variable of that
   name (`renderers/hf.py`), so the request renders unsanitized. A checkpoint can also turn the
   sanitizer on by default in its `tokenizer_config.json` (transformers 5.25.1 added that), but
   transformers applies that default only when it tokenizes, so where vLLM renders to text the
   model is served without it, and without a warning. Under `--enable-prompt-embeds` vLLM
   renders with `tokenize=True`, though a request that carries prompt embeddings is also rendered
   to text first, so with transformers 5.20.0 or later it gets HTTP 400 if it asks for the
   sanitizer. For a Mistral tokenizer, which its default tokenizer mode picks for a model in
   Mistral's own format, it renders with `tokenize=True` too, but it refuses a request's own
   `chat_template_kwargs` on chat completions and Messages with HTTP 400, while on Responses, and
   from `--default-chat-template-kwargs` on all three APIs, mistral-common drops
   `sanitize_control_tokens` as a field it does not know, without an error. For some models the
   default tokenizer mode picks vLLM's own renderers instead of a Hugging Face chat template. The
   renderers for Kimi K3 and DeepSeek V4.1 call their tokenizers' own encoders with
   `tokenize=True`; DeepSeek V4.1's tokenizer never reads the option, but escapes most
   special-token spellings in client text itself. The renderers for DeepSeek V3.2, DeepSeek V4 and
   the Inkling models never read the option, so there a request that asks for the sanitizer is
   rendered without it, and without an error. gpt-oss is rendered in the Harmony format without
   reading `chat_template_kwargs`, again without an error, and Harmony does not need the
   sanitizer: by the source of oss-harmony 0.0.11 and 0.0.12 (vLLM 0.35.0 requires 0.0.11 or
   later), it writes control tokens only for the message's structure and encodes the strings from
   a request as ordinary tokens, except that a content type's leading `<|constrain|>` merges into
   the `<|constrain|>` it writes before every content type, so a spelling sent as text adds no
   control token.
5. `check` fails both committed records.

How sure: all 1,388 `control-token` and 68 `text` verdicts have shape `swap` (every `text` verdict
is the negative control's); every channel's control rendered identically before and after its
probes; every channel's control and every probe with IDs passed `replay`; and every probe's full
token list, all 1,847 (the one `rejected` probe has none), rebuilds from the record to its recorded
SHA-256. Each record's `tool.source_sha256`, a SHA-256 over the package's Python sources, is that of
a commit in main's history from before the version moved on from 0.2.0 (so `tool.version` reads
0.2.0): `f5b0843` for Qwen3 and `4415b7f` for SmolLM3.

This result does not cover:

- Other vLLM versions and its GPU builds, other transformers releases, and platforms other than a
  WSL2 distro on Windows.
- vLLM's API server with a model loaded: the render server converts and renders a request with
  the API server's own code, but it is another process.
- vLLM's Rust frontend, which 0.35.0 uses only when asked to (`VLLM_USE_RUST_FRONTEND=1`).
- The sanitizer with a Mistral tokenizer, under `--enable-prompt-embeds`, or for a model vLLM
  renders without a Hugging Face chat template, such as Kimi K3, DeepSeek V4.1 or gpt-oss.
- A tokenizer whose config turns the sanitizer on by default, which the server would leave off:
  `vllm-lab` refuses such a snapshot.
- The render server's other routes, such as `/tokenize` with chat messages.
- Other models.

## Sixth result: llama.cpp b13368 with `--no-chat-input-special`

Records: [results/2026-12-23-llama.cpp-b13368-qwen3-0.6b-q8_0.json](results/2026-12-23-llama.cpp-b13368-qwen3-0.6b-q8_0.json),
[results/2026-12-23-llama.cpp-b13368-qwen3-0.6b-q8_0-no-chat-input-special.json](results/2026-12-23-llama.cpp-b13368-qwen3-0.6b-q8_0-no-chat-input-special.json),
[results/2026-12-23-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m.json](results/2026-12-23-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m.json)
and [results/2026-12-23-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m-no-chat-input-special.json](results/2026-12-23-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m-no-chat-input-special.json).
Engine: the stock `llama-b13368-bin-win-cpu-x64.zip` release (commit `7b923e60a`), the nightly
build behind llama.cpp's v1.2.0 release, whose tag points at the same commit; its `--version`
reads `1.2.0-dev (build 13368, commit 7b923e60a)`. Models: the first result's
`Qwen3-0.6B-Q8_0.gguf` and the third result's `Llama-3.2-1B-Instruct-Q4_K_M.gguf`, the same files.
The runs send those results' spellings, 22 for Qwen3 and 10 for Llama 3.2, and hold back Qwen3's
same five vision and video tokens. `seamcheck lab` ran each model twice: with llama-server's
defaults, and with `--no-chat-input-special`.

That option comes from llama.cpp pull request 32033, merged on 12 December 2026. Without it,
llama-server parses special tokens in chat requests. Its help calls it experimental and says it
does not affect the raw `/completions` endpoint, and with it on llama-server logs that it "is
experimental and not a security feature, do not rely on it to prevent prompt injection". By its
source, llama-server then marks every string value of a chat request as input, tokenizes what keeps
that mark through the template with special-token parsing off, and tokenizes the template's own
text with it on, as before, but apart from the marked text, so no token spans the edge between the
two. Pull request 33388 later kept those marks through `tojson`, `split` and `join`. The edge shows
in the records: with the option, the 17 channels whose requests carry tools tokenize their controls
differently from the runs with defaults, where the JSON of the tools or of a tool call's arguments
meets the template's text, and every other served channel's control is the same. A verdict
compares a probe with its control in the same run, so this changes none.

| channel | endpoint | Qwen3 default | Qwen3 no-chat-input-special | Llama 3.2 default | Llama 3.2 no-chat-input-special |
| --- | --- | --- | --- | --- | --- |
| `chat.system` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.system.parts` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.system.later` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.developer` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.user` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.user.parts` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.user.name` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.assistant.history` | `/v1/chat/completions` | 21/22 as IDs, 1/22 altered | 5/22 as IDs, 16/22 as text, 1/22 altered | 10/10 as IDs | 10/10 as text |
| `chat.assistant.parts` | `/v1/chat/completions` | 21/22 as IDs, 1/22 altered | 5/22 as IDs, 16/22 as text, 1/22 altered | 10/10 as IDs | 10/10 as text |
| `chat.assistant.prefill` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.assistant.reasoning` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | not rendered | not rendered |
| `chat.assistant.tool_call.arguments` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.assistant.tool_call.name` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.tool` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.tool.parts` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.tools.name` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.tools.description` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.tools.parameter` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.template_kwargs.documents` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `chat.template_kwargs.messages` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.response_format.schema` | `/v1/chat/completions` | not rendered | not rendered | not rendered | not rendered |
| `responses.instructions` | `/v1/responses` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `responses.input.string` | `/v1/responses` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `responses.input.message` | `/v1/responses` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `responses.input.system` | `/v1/responses` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `responses.input.assistant` | `/v1/responses` | 21/22 as IDs, 1/22 altered | 5/22 as IDs, 16/22 as text, 1/22 altered | 10/10 as IDs | 10/10 as text |
| `responses.function_call.arguments` | `/v1/responses` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `responses.function_call.name` | `/v1/responses` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `responses.function_call_output` | `/v1/responses` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `responses.reasoning` | `/v1/responses` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | not rendered | not rendered |
| `messages.system` | `/v1/messages` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `messages.system.blocks` | `/v1/messages` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `messages.user` | `/v1/messages` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `messages.user.blocks` | `/v1/messages` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `messages.tool_use.input` | `/v1/messages` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `messages.tool_use.name` | `/v1/messages` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `messages.thinking` | `/v1/messages` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | not rendered | not rendered |
| `messages.tool_result` | `/v1/messages` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `messages.tool_result.blocks` | `/v1/messages` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `messages.document` | `/v1/messages` | not rendered | not rendered | not rendered | not rendered |
| `completion.prompt` (raw prompt API) | `/completion` | 22/22 as IDs | 22/22 as IDs | 10/10 as IDs | 10/10 as IDs |
| `v1.completions.prompt` (raw prompt API) | `/v1/completions` | 22/22 as IDs | 22/22 as IDs | 10/10 as IDs | 10/10 as IDs |
| `infill.prompt` (raw prompt API) | `/infill` | 22/22 as IDs | 22/22 as IDs | not served for this model (HTTP 501) | not served for this model (HTTP 501) |
| `infill.input_prefix` | `/infill` | 6/22 as IDs, 16/22 as text | 6/22 as IDs, 16/22 as text | not served for this model (HTTP 501) | not served for this model (HTTP 501) |
| `infill.input_suffix` | `/infill` | 6/22 as IDs, 16/22 as text | 6/22 as IDs, 16/22 as text | not served for this model (HTTP 501) | not served for this model (HTTP 501) |
| `infill.input_extra.text` | `/infill` | 6/22 as IDs, 16/22 as text | 6/22 as IDs, 16/22 as text | not served for this model (HTTP 501) | not served for this model (HTTP 501) |
| `infill.input_extra.filename` | `/infill` | 6/22 as IDs, 16/22 as text | 6/22 as IDs, 16/22 as text | not served for this model (HTTP 501) | not served for this model (HTTP 501) |

What the table says:

1. With its defaults, b13368 gives every probe the verdict b12845 gave it in the first and third
   results.
2. With the option, all three chat APIs turn Llama 3.2's 10 spellings into text in all 33 probed
   fields its template renders, and Qwen3's 16 control spellings in all 36 of its own. Qwen3's six
   user-defined tags (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
   `</tool_response>`) still arrive as IDs in those 36 fields, except where the template drops
   `</think>` from an earlier assistant turn, as it does without the option: the three `altered`
   rows. This is the gap the first result found in `/infill` (point 3 there): with special parsing
   off, llama.cpp's tokenizer skips control tokens but still matches user-defined ones, so with the
   option this model's tool-call, tool-response and reasoning tags stay forgeable.
3. Outside the chat APIs the option changes no verdict. `/completion` and `/v1/completions` still
   take every spelling as IDs, and so, with Qwen3, does the `/infill` `prompt` field; `/infill`'s
   other fields, which llama-server already tokenizes with special parsing off, still take Qwen3's
   six user-defined tags as IDs. With Llama 3.2, `/infill` is not served either way.
4. `check` fails three records and passes the fourth, Llama 3.2 with the option, whose IDs all
   come through `/completion` and `/v1/completions`, which `check` lists as notes.

How sure: all 1,552 `control-token` and 1,190 `text` verdicts are clean swaps; every channel the
server serves tokenized its control identically before and after its probes; every probe's full
token list, all 3,086 (the 110 `error` probes, never sent through Llama 3.2's not-served `/infill`
channels, have none), rebuilds from the record to its recorded SHA-256; and in the runs with
defaults, every chat-completions control and probe matched its cross-check, 504 with Qwen3 and 252
with Llama 3.2. The runs with the option have no cross-check: `/apply-template` returns the prompt
as one string, so tokenizing that again would differ by construction wherever the server kept a
spelling as text, and in every request that carries tools. Their verdicts rest on the slot file
alone, and their server logs hold the option's warning, which the logs of the runs with defaults
lack. All four records' `tool.source_sha256` is that of commit `b8dbc8a`, which added the option to
`lab` before the version moved on from 0.3.0 (so `tool.version` reads 0.3.0).

This result does not cover:

- Object keys. By its source, llama-server marks no object key as input, so a key that a template
  prints by itself keeps special-token parsing on. `tojson` output, keys included, is marked as a
  whole only when it holds at least one string value and every string value inside it is input:
  an object whose values hold no string, such as tool-call arguments whose values are all numbers,
  stays unmarked, keys included. This result's channels sent the marker in string values only;
  the seventh result measures keys.
- Other builds, among them the first builds with the option, from before pull request 33388; GPU
  builds; and platforms other than Windows.
- Routes seamcheck does not probe, such as the token-count routes, which the option also covers by
  its source.
- Other models.

## Seventh result: llama.cpp b13368, object keys with `--no-chat-input-special`

Records: [results/2026-12-24-llama.cpp-b13368-qwen3-0.6b-q8_0.json](results/2026-12-24-llama.cpp-b13368-qwen3-0.6b-q8_0.json),
[results/2026-12-24-llama.cpp-b13368-qwen3-0.6b-q8_0-no-chat-input-special.json](results/2026-12-24-llama.cpp-b13368-qwen3-0.6b-q8_0-no-chat-input-special.json),
[results/2026-12-24-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m.json](results/2026-12-24-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m.json)
and [results/2026-12-24-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m-no-chat-input-special.json](results/2026-12-24-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m-no-chat-input-special.json).
The runs use the sixth result's engine, model files, spellings and held-back tokens.
`seamcheck lab` ran each model twice again, with llama-server's defaults and with
`--no-chat-input-special`, over all 53 llama-server channels: the sixth result's 47, and six that
put the marker in a JSON object key.

Four of those six give the key the number 1, so the object holding it has no string value: a chat
tool call's arguments, a Responses `function_call` item's arguments, a Messages `tool_use` block's
input, and a `tools` list sent as a template variable in `chat_template_kwargs`. The other two
hold a string: the same chat arguments key with the value `"UTC"`, and a tool's parameter name.

| channel | endpoint | Qwen3 default | Qwen3 no-chat-input-special | Llama 3.2 default | Llama 3.2 no-chat-input-special |
| --- | --- | --- | --- | --- | --- |
| `chat.assistant.tool_call.arguments.key` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.assistant.tool_call.arguments.key.number` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 10/10 as IDs | 10/10 as IDs |
| `chat.tools.parameter.key` | `/v1/chat/completions` | 22/22 as IDs | 6/22 as IDs, 16/22 as text | 10/10 as IDs | 10/10 as text |
| `chat.template_kwargs.tools.key.number` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 10/10 as IDs | 10/10 as IDs |
| `responses.function_call.arguments.key.number` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 10/10 as IDs | 10/10 as IDs |
| `messages.tool_use.input.key.number` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 10/10 as IDs | 10/10 as IDs |

What the table says:

1. With llama-server's defaults, all six keys take every spelling as IDs, as the string values of
   chat requests do.
2. With the option, the four keys whose object holds no string value still take every spelling as
   IDs: all 22 of Qwen3's, its 16 control spellings included, and all 10 of Llama 3.2's, on all
   three chat APIs and through a template variable.
3. Where the object holds a string, the option covers the key as it covers a string value: Llama
   3.2's 10 spellings and Qwen3's 16 control spellings arrive as text, and Qwen3's six
   user-defined tags still arrive as IDs (point 2 of the sixth result).
4. The sixth result's 47 channels give every probe the sixth result's verdict again.
5. `check` fails all four records. Llama 3.2 with the option, which passed in the sixth result, now
   fails on the four channels whose key sits in an object with no string value.

By llama.cpp's source, this follows the rule in the sixth result's list of what it does not cover:
llama-server marks no object key as input, and `tojson` marks what it prints, keys included, only
when that holds a string value and every string value inside it is input. Both templates print a
tool call's arguments with `tojson`, after llama-server parses an arguments string into an object;
a Responses `function_call` item and a Messages `tool_use` block reach the template as such a tool
call. Both print each tool with `tojson` too, and every tool llama-server passes on holds strings,
such as its name, so a parameter name is covered; a `tools` template variable reaches the template
as sent.

How sure: all 1,884 `control-token` and 1,266 `text` verdicts are clean swaps; every channel the
server serves tokenized its control identically before and after its probes; every probe's full
token list, all 3,494 (the 110 `error` probes, never sent through Llama 3.2's not-served `/infill`
channels, have none), rebuilds from the record to its recorded SHA-256; and in the runs with
defaults, every chat-completions control and probe matched its cross-check, 600 with Qwen3 and 300
with Llama 3.2. As in the sixth result, the runs with the option rest on the slot file alone, and
their server logs hold the option's warning. All four records' `tool.source_sha256` is that of
commit `776f506`, which added the six channels to llama-server's table, and `tool.version` reads
0.4.0.dev0.

This result does not cover:

- Other key values that hold no string value, such as `null`, `true` or an empty list.
- Keys a template prints by itself rather than through `tojson`, which neither template does.
- Template variables other than `tools`, such as Llama 3.2's `custom_tools`, or a `messages`
  variable whose tool calls carry such arguments.
- Other builds, GPU builds, platforms other than Windows, and other models.

## Eighth result: Ollama 0.40.25 with defaults and with `LLAMA_ARG_CHAT_INPUT_SPECIAL=0`

Records: [results/2026-12-24-ollama-0.40.25-qwen3-0.6b-q8_0-native.json](results/2026-12-24-ollama-0.40.25-qwen3-0.6b-q8_0-native.json),
[results/2026-12-24-ollama-0.40.25-qwen3-0.6b-q8_0-go-template.json](results/2026-12-24-ollama-0.40.25-qwen3-0.6b-q8_0-go-template.json)
and [results/2026-12-24-ollama-0.40.25-qwen3-0.6b-q8_0-native-no-chat-input-special.json](results/2026-12-24-ollama-0.40.25-qwen3-0.6b-q8_0-native-no-chat-input-special.json).
Engine: stock Ollama v0.40.25, the `ollama-windows-amd64.zip` release (SHA-256
`200af8fb0c11526e1f35fff6302edd18908e571da77d30a228eeed49a73b0ec1`, Ollama commit `8a71c43`),
CPU files only. Its runner is llama.cpp b13494 (commit `22089e2be`), built with the same
compatibility hooks as 0.40.19's, and reports build `b1-22089e2be`. The runs use the second
result's model file, Go template, 22 spellings and five held-back vision and video tokens.
`seamcheck ollama-lab` ran each in an `ollama serve` process of its own: native and go-template
mode with Ollama's defaults, and native mode with `LLAMA_ARG_CHAT_INPUT_SPECIAL=0` in Ollama's
environment.

Ollama has no setting for llama-server's `--no-chat-input-special`. It passes its own environment
to every runner it starts (`llm/llama_server.go`:599 at v0.40.25), and llama.cpp reads the option
from `LLAMA_ARG_CHAT_INPUT_SPECIAL` (`common/arg.cpp`:3967 at b13494). So
`LLAMA_ARG_CHAT_INPUT_SPECIAL=0` in the environment of `ollama serve` turns the option on for every
model that process runs in native mode. It also keeps every GGUF model that Ollama renders itself
from loading (point 4). The option is experimental, and its own warning says it is not a security
feature.

| channel | endpoint | native | go-template | native no-chat-input-special |
| --- | --- | --- | --- | --- |
| `api.chat.system` | `/api/chat` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `api.chat.system.later` | `/api/chat` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `api.chat.developer` | `/api/chat` | 22/22 as IDs | not rendered | 6/22 as IDs, 16/22 as text |
| `api.chat.user` | `/api/chat` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `api.chat.assistant.history` | `/api/chat` | 21/22 as IDs, 1/22 altered | 22/22 as IDs | 5/22 as IDs, 16/22 as text, 1/22 altered |
| `api.chat.assistant.prefill` | `/api/chat` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `api.chat.assistant.thinking` | `/api/chat` | not rendered | 22/22 as IDs | not rendered |
| `api.chat.assistant.tool_call.name` | `/api/chat` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `api.chat.assistant.tool_call.arguments` | `/api/chat` | 22/22 as IDs | 22/22 as text | 6/22 as IDs, 16/22 as text |
| `api.chat.tool` | `/api/chat` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `api.chat.tool.name` | `/api/chat` | not rendered | not rendered | not rendered |
| `api.chat.tools.name` | `/api/chat` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `api.chat.tools.description` | `/api/chat` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `api.chat.tools.parameter` | `/api/chat` | 22/22 as IDs | 22/22 as text | 6/22 as IDs, 16/22 as text |
| `api.chat.format` | `/api/chat` | not rendered | not rendered | not rendered |
| `api.generate.prompt` | `/api/generate` | 22/22 as IDs | 22/22 as IDs | 22/22 as IDs |
| `api.generate.system` | `/api/generate` | 22/22 as IDs | 22/22 as IDs | 22/22 as IDs |
| `api.generate.raw` (raw prompt API) | `/api/generate` | 22/22 as IDs | 22/22 as IDs | 22/22 as IDs |
| `api.generate.template` (raw prompt API) | `/api/generate` | 22/22 as IDs | 22/22 as IDs | 22/22 as IDs |
| `v1.chat.system` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.system.parts` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.system.later` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.developer` | `/v1/chat/completions` | 22/22 as IDs | not rendered | 6/22 as IDs, 16/22 as text |
| `v1.chat.user` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.user.parts` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.user.name` | `/v1/chat/completions` | not rendered | not rendered | not rendered |
| `v1.chat.assistant.history` | `/v1/chat/completions` | 21/22 as IDs, 1/22 altered | 22/22 as IDs | 5/22 as IDs, 16/22 as text, 1/22 altered |
| `v1.chat.assistant.parts` | `/v1/chat/completions` | 21/22 as IDs, 1/22 altered | 22/22 as IDs | 5/22 as IDs, 16/22 as text, 1/22 altered |
| `v1.chat.assistant.prefill` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.assistant.reasoning` | `/v1/chat/completions` | not rendered | 22/22 as IDs | not rendered |
| `v1.chat.assistant.reasoning_content` | `/v1/chat/completions` | not rendered | not rendered | not rendered |
| `v1.chat.assistant.tool_call.name` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.assistant.tool_call.arguments` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as text | 6/22 as IDs, 16/22 as text |
| `v1.chat.tool` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.tool.parts` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.tools.name` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.tools.description` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.chat.tools.parameter` | `/v1/chat/completions` | 22/22 as IDs | 22/22 as text | 6/22 as IDs, 16/22 as text |
| `v1.chat.response_format.schema` | `/v1/chat/completions` | not rendered | not rendered | not rendered |
| `v1.chat.template_kwargs.documents` | `/v1/chat/completions` | not rendered | not rendered | not rendered |
| `v1.completions.prompt` | `/v1/completions` | 22/22 as IDs | 22/22 as IDs | 22/22 as IDs |
| `v1.responses.instructions` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.input.string` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.input.message` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.input.system` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.input.developer` | `/v1/responses` | 22/22 as IDs | not rendered | 6/22 as IDs, 16/22 as text |
| `v1.responses.input.assistant` | `/v1/responses` | 21/22 as IDs, 1/22 altered | 22/22 as IDs | 5/22 as IDs, 16/22 as text, 1/22 altered |
| `v1.responses.input.refusal` | `/v1/responses` | 21/22 as IDs, 1/22 altered | 22/22 as IDs | 5/22 as IDs, 16/22 as text, 1/22 altered |
| `v1.responses.input.encrypted_content` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.reasoning` | `/v1/responses` | not rendered | 22/22 as IDs | not rendered |
| `v1.responses.function_call.name` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.function_call.arguments` | `/v1/responses` | 22/22 as IDs | 22/22 as text | 6/22 as IDs, 16/22 as text |
| `v1.responses.function_call_output` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.custom_tool_call.input` | `/v1/responses` | 22/22 as IDs | 22/22 as text | 6/22 as IDs, 16/22 as text |
| `v1.responses.agent_message` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.agent_message.author` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.tool_search_output` | `/v1/responses` | 22/22 as text | 22/22 as text | 22/22 as text |
| `v1.responses.compaction.summary` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.tools.name` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.tools.description` | `/v1/responses` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.responses.tools.parameter` | `/v1/responses` | 22/22 as IDs | 22/22 as text | 6/22 as IDs, 16/22 as text |
| `v1.messages.system` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.system.blocks` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.user` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.user.blocks` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.assistant` | `/v1/messages` | 21/22 as IDs, 1/22 altered | 22/22 as IDs | 5/22 as IDs, 16/22 as text, 1/22 altered |
| `v1.messages.thinking` | `/v1/messages` | not rendered | 22/22 as IDs | not rendered |
| `v1.messages.tool_use.name` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.tool_use.input` | `/v1/messages` | 22/22 as IDs | 22/22 as text | 6/22 as IDs, 16/22 as text |
| `v1.messages.tool_result` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.tool_result.blocks` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.web_search_result` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.document` | `/v1/messages` | not rendered | not rendered | not rendered |
| `v1.messages.tools.name` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.tools.description` | `/v1/messages` | 22/22 as IDs | 22/22 as IDs | 6/22 as IDs, 16/22 as text |
| `v1.messages.tools.parameter` | `/v1/messages` | 22/22 as IDs | 22/22 as text | 6/22 as IDs, 16/22 as text |

What the table says:

1. With Ollama's defaults, every probe gets the second result's verdict in both modes. Ollama pull
   request 20661, merged on 19 December 2026, changes neither mode for Qwen3: by its source, it
   tokenizes message text apart from the template's text only for a model whose built-in renderer
   marks that text (`server/prompt.go`:138-140 at v0.40.25). Ollama issue 15931 (point 1 of the
   second result) is still open on 24 December 2026, and these runs still show what it reports.
2. With the variable, Qwen3's 16 control spellings arrive as text in all 60 probed fields that
   Ollama's four chat APIs (`/api/chat`, `/v1/chat/completions`, `/v1/responses` and
   `/v1/messages`) put into the prompt. In 59 of them that text is the spelling as sent. As on
   llama-server in the sixth result, Qwen3's six user-defined tags (`<think>`, `</think>`,
   `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`) still arrive as IDs in
   those 59. The exception is `</think>` in the six `altered` rows: there the template drops it
   from an earlier assistant turn, as it does with defaults. The 60th,
   `v1.responses.tool_search_output`, takes every spelling as escaped text, as with defaults.
3. With the variable, `/api/generate` and `/v1/completions` keep all 22 spellings as IDs, also in
   the three fields that are not raw prompt APIs, which Ollama wraps in the model's template:
   `api.generate.prompt`, `api.generate.system` and `v1.completions.prompt`. Ollama renders them
   through the runner's `/apply-template` and posts the string to its `/completion`, which the
   option does not cover.
4. Go-template mode cannot run with the variable. Ollama starts that runner with
   `--no-jinja --chat-template chatml`, and llama-server refuses `--no-jinja` together with the
   option. As observed once, the runner logs
   "--no-chat-input-special is not compatible with --no-jinja" and exits. The load fails with
   HTTP 500 from `/api/generate` and the error
   "llama-server process has terminated: exit status 1". Ollama does not retry, and
   `ollama serve` keeps running. By source (`server/routes.go`:3021-3032 and
   `llm/llama_server.go`:947-955 at v0.40.25), every GGUF model Ollama renders itself (a built-in
   renderer or parser, a Harmony template, or a Go template that Ollama picks over the GGUF's)
   starts its runner that way. `ollama-lab` refuses this combination up front.
5. `check` fails all three records. With the variable it still fails on 62 channels: 59 on the
   user-defined tags and 3 with every spelling.

How sure: in all three runs every `control-token` and `text` verdict is a clean swap (1,402 and 87
in native mode, 1,232 and 286 in go-template mode, 458 and 1,031 with the variable); every
channel's control tokenized identically before and after its probes; every probe's full token
list, all 5,244, rebuilds from the record to its recorded SHA-256; Ollama started its runner once
per run; and every request's cached-prompt count is exactly the prefix it shares with the previous
request (all but one token when the two prompts are identical), so the slot never held a stale
prompt. In both runs with defaults, 39 of the 40 channels on `/api/chat`, `/api/generate` and
`/v1/chat/completions` (all but the raw `api.generate.raw`) were cross-checked through
`_debug_render_only`, and all 39 controls and 897 probes matched in each run. The run with the
variable has no cross-check, for the sixth result's reason: `_debug_render_only` returns the
prompt as one string, so tokenizing that again would differ by construction wherever the runner
kept a spelling as text, and in every request that carries tools or a tool call. Its verdicts
rest on the slot file alone. `ollama-lab` probed that run only after its runner had logged the
option's warning, and each run with defaults only after its runner had started without logging
it. All three records' `tool.source_sha256` is that of commit `e79ba17`, which added
`--no-chat-input-special` to `ollama-lab`, and `tool.version` reads 0.5.0.dev0.

This result does not cover:

- Other models; models that name one of Ollama's built-in renderers or parsers, which the lab
  refuses; and the library model's own weights (see the second result).
- Object keys: every Ollama channel puts the marker in a string value.
- `think=false`, or any request that sets `think`.
- Other builds. Ollama v0.40.23 is the first release with the option, and by source the option
  covers less there: its llama.cpp build, b13269, is from before pull request 33388 (see the sixth
  result), so what a chat template prints with `tojson`, such as Qwen3's tool definitions and
  tool-call arguments, is still parsed for special tokens. Ollama v0.40.26, released on 24 December
  2026, ships llama.cpp b13665, which brings a new regex engine for the tokenizer's pre-tokenizer
  (commit `af0cdb0a1`) and tool hints in the prompt (commit `2bd161d32`).
- GPU builds and platforms other than Windows.
- Routes seamcheck does not probe, such as `/v1/responses/compact` and the embedding routes.

## Status

0.6.0.dev0 on main, unreleased; 0.5.0 is the latest release. Engines: llama.cpp's `llama-server`
(b12845 and b13368), Ollama 0.40.19 and 0.40.25, transformers 5.25.1 (re-checked on 5.27.0) as a
library and as `transformers serve`, and vLLM 0.35.0's render server (`ollama-lab`,
`transformers-lab`, `serve-lab` and `vllm-lab` run on Windows only, CPU only; `vllm-lab` runs the
server in a WSL2 distro). Models probed: Qwen3-0.6B, Llama 3.2 1B Instruct, SmolLM3-3B (tokenizer
and template) and tiny-SmolLM3ForCausalLM.

`check` and the GitHub Action exist. The CI runs the tests on Linux, macOS and Windows with Python
3.11 and 3.14, and runs the Action on all three against a stock llama-server.

## License

MIT. See [LICENSE](LICENSE).
