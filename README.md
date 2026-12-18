<p align="center">
  <a href="https://github.com/cyberjaeger-coder/openwebui-vision-router-max-suite">
    <img src="https://img.shields.io/badge/Open%20WebUI-Vision%20Router%20MAX%20Suite-1f6feb" alt="Repo">
  </a>
  <a href="https://github.com/cyberjaeger-coder/openwebui-vision-router-max-suite/releases">
    <img src="https://img.shields.io/badge/Releases-latest-blue" alt="Releases">
  </a>
  <a href="https://github.com/cyberjaeger-coder/openwebui-vision-router-max-suite/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MPL--2.0-purple" alt="License">
  </a>
</p>

<h1 align="center">Vision Quality Router Suite (Open WebUI)</h1>

<p align="center">
  A practical Open WebUI suite that adds <b>robust image handling</b> to any text LLM using an Ollama vision side-call,
  quality gating, optional OCR and verifier checks, and optional follow-up pipes — optimized for low hardware.
</p>

---

## What this suite does

This suite improves reliability for image+text chats by preferring **accuracy and clarification** over confident guessing:

- **Vision side-call (Ollama VLM)** without changing your main text LLM
- **Works for the whole conversation**: images sent earlier are analysed once, remembered, and never reach the text model again
- **Follow-up questions about an image** ("and what colour is the background?") are answered by looking at the image again with the new question
- **Quality gate + one retry** (optional) when the vision output is weak
- **Optional OCR-only pass** when the user is clearly asking “what does it say?” and OCR is missing
- **Optional verifier pass** for grounding / hallucination risk estimation
- **Clear “ask questions instead of hallucinating” behavior** when evidence is insufficient
- **Exact facts from diagrams, tables and drawings** (optional [Vision Service](#4-vision-service-optional)):
  text with positions, boxes and the arrows between them, table cells with merged rows, process columns, arrow
  colours and directions are *measured* by pixel analysis instead of guessed; the vision model is used for what a
  drawing means. The filter finds the service by itself; without it nothing changes
- **A tool to look again** (optional [`look_at_image`](#5-tool--look-at-image-optional)): a text-only model can ask one specific
  question about a picture of the chat, or about one region of it ("what does the small plate in the bottom right say?"),
  instead of living with the first description
- Optional follow-up pipes for:
  - **Vision Follow-up** (targeted missing-details query)
  - **Graph/Diagram extraction** (nodes/edges/labels/legend with minimal interpretation)

---

## Components

### 1) Filter — Dynamic Vision Router Max (Vision Quality Router)
**What it does**
- Detects images in **every** user message (Open WebUI resends the whole chat on each turn, so an image from
  an earlier message is still in the request). PDFs and other documents are left alone.
- Calls an Ollama vision model (side-call), once per new image
- Enforces structured output: `SUMMARY / DETAILS / OCR / UNCERTAINTY`
- Scores quality; retries once if weak (optional)
- If OCR seems missing and the user likely asked “what does it say”, runs an OCR-only pass (optional)
- Runs a verifier pass to estimate grounding / hallucination risk (optional / conditional)
- Removes the raw image(s) from the messages (a text-only model must never receive them) and leaves a short
  marker such as `[IMAGE 1 attached by the user. The analysis is in the system context.]`
- Injects the final vision bundle into the conversation as **one system message**
- If quality gate trips, instructs the main model to ask **1–2 targeted questions** instead of hallucinating
- If the vision backend fails, the main model is told so (`VISION ANALYSIS FAILED … do not guess`) instead of
  being left to invent an answer

**Output injection**
- Adds a `VISION ANALYSIS` block and a `VERIFIER RESULT` block into context.
- Does **not** change the main model. Your text LLM remains the answering model.

### 2) Pipe — Vision Follow-up Pipe
**What it does**
- When the vision output is unclear / missing details, this pipe runs a second targeted vision query focusing only on missing elements.
- Appends a `VISION_FOLLOWUP_RESULT` message into the chat.

### 3) Pipe — Graph Follow-up Pipe
**What it does**
- When the image is a diagram/flowchart/graph, this pipe requests **structure extraction**
  (nodes, edges, labels, legend) with minimal interpretation.
- Appends a `GRAPH_FOLLOWUP_RESULT` message into the chat.

### 4) Vision Service (optional)
A small local web service (Python standard library server, `127.0.0.1:8791`, installed by one command: see
[Installation](#4-install-the-vision-service-optional)) that does the heavy part of the image analysis next to Open WebUI.
A vision language model reads *what a picture means* well, but on diagrams and tables it is unreliable about *where
things are and how they connect*: which arrow points where, which cell is merged, which drawing sits beside which row.
The service finds those facts with classical image analysis and OCR, in layers:

| Layer | What it finds | How |
|---|---|---|
| 1. Text with positions | every text line and word with box and colour | PP-OCRv5 (Latin, Polish included) via RapidOCR and ONNX Runtime, CPU |
| 2. Structure | boxes and their text, arrow-anchored connections, tables with merged cells, process columns | colour and outline segmentation, skeleton line ends, grid reconstruction |
| 3. Objects | labelled block arrows (letter, colour, direction), solid or dashed vertical lines and which arrow touches which, picture regions cut out as crops | flat-colour components, silhouette width profile, glyph OCR |
| 4. Meaning | what each cut-out drawing depicts, the whole image | **the vision model** (MiniCPM-V in the tested setup), as before |

What the filter does with it:
- The measured report goes to the text model under its own header, with the instruction to trust it over the vision
  model on positions, connections, table cells, arrows and lines. The `SUMMARY / DETAILS / OCR / UNCERTAINTY` headers
  of the vision analysis stay as they were.
- The report ends with a section `FULL TEXT` that repeats, in full, every box text and free line that the outline above
  it shows shortened (up to 1,200 characters per entry and 4,000 in all). Without it a long box text reached the text
  model cut to about 60 characters. It stays last: the filter's `structure_max_chars` trim cuts the report from its end.
- Up to `structure_max_crops` cut-out drawings per image go to the vision model one by one ("what does this drawing
  depict"), with the measured directions and line styles given as facts it must not contradict.
- The service can also run the whole analysis (the filter file is its engine: prompts, quality gate, retries and the
  "never store an error" rules exist once), queue images one at a time, and keep finished analyses in a SQLite file
  for 30 days, so a restart of Open WebUI or of the service forgets nothing.
- **Nothing leaves your network.** The OCR models run locally. The service listens on `127.0.0.1` by default and, while
  it does, answers only requests addressed to a loopback name. At run time it calls out only to the vision backend that
  the filter's valves name: the same calls the filter made itself before.
- **Without the service nothing changes.** The filter looks for it by itself (`vision_service_url = auto`), once a
  minute at most, and works as in 0.5.x when it is not there.

How well it works, measured 2026-12-16 and -17 (the details and caveats are in
[`tools/vrm_structure/README.md`](tools/vrm_structure/README.md)):
344 of 349 checkable facts (98.6 %) on 32 synthetic pictures nobody tuned on, and 77 of 77 on three real Polish
dental diagrams that were used while building it (in-sample). "98 %" means the share of *checkable structural facts*
on those sets, not "98 % of everything a human reads"; real scans and photos will score lower.
The `FULL TEXT` section matters for the words: on four real pictures with a known text of 350 words in all, the report
carried 201 of those words before the section existed and 342 with it (counts only; the texts stay with the author).

### 5) Tool — Look at image (optional)
`openwebui_tools/look_at_image_tool.py`. A normal Open WebUI tool with one function, `look_at_image(question, image, region)`.
The text model calls it when the picture analysis it was given lacks a detail, is unclear or contradicts itself.
- `question`: one specific question (the tool spec asks the model to write it in English, which the vision model follows best;
  text in the picture is quoted in its own language).
- `image`: the picture number from the analysis (`IMAGE 2` is `2`); empty = the newest picture of the chat.
- `region`: empty = the whole picture; `x0,y0,x1,y1` in the pixels of the structure report (x to the right, y downward); or
  words: `top half`, `bottom right`, `left third`, `center`. A region is much sharper than the whole picture: small text is
  read at its own size or scaled up, and the Vision Service adds **measured** text, boxes and arrows of that cut-out.
- The reply is text only: `LOOK RESULT (IMAGE n, whole picture | cut-out x..-.. y..-.. of WxH px; model=...)`, the vision
  model's answer and, for a cut-out and when the Vision Service is installed, `MEASURED FACTS`. A failure is
  `LOOK FAILED: ...` ("do not guess"), never an empty answer.
- **The tool does not hold pictures, the filter does.** With `look_enabled` (default on) the filter keeps the pictures of each
  chat **in memory only**: never on disk, never in the log, under the key *user id + chat id* (nothing is kept without both),
  for 30 minutes after the last request or look (`look_store_ttl_s`), at most 64 MB for all chats together
  (`look_store_max_mb`, least recently used first). A restart of Open WebUI forgets them; the tool then answers `LOOK FAILED`
  and the user sends the picture again. One chat can never look at another chat's pictures.
- At most 4 looks per answer (`look_max_calls`), each one a call to the vision model (tens of seconds on a CPU-only model).

---

## Compatibility / Tested models

This suite has been **tested only** with the **openbmb MiniCPM vision models** and they are **highly recommended**:

- openbmb (organization): https://huggingface.co/openbmb  
- MiniCPM collections: https://huggingface.co/collections/openbmb/minicpm-o-and-minicpm-v  

Other VLMs may work, but are currently **not verified** by this project.

Version 0.5.0 was validated end to end on **Open WebUI 0.14.0** with a MiniCPM-V vision model behind an
Ollama-compatible endpoint and a text-only model as the main model, plus an offline test suite (see
[Development](#development)).

---

## EU language support (i18n)

This suite supports a **language preset** for the *content* of vision output.

- `language_preset = auto` (default): follows the user language when possible
- Or force a language: `en`, `pl`, `de`, `fr`, `es`, `it`

For stable parsing and interoperability, section headers remain consistent:
`SUMMARY / DETAILS / OCR / UNCERTAINTY`

---

## Architecture (high-level)

Goal: add reliable vision to any text LLM without switching the main answering model.

### Data flow (happy path)

User message (image)  
→ Filter: Dynamic Vision Router Max  
→ find images in all user messages (numbered conversation-wide: IMAGE 1, IMAGE 2, …)  
→ side-call to Ollama VLM (bounded tokens), skipped when a stored analysis can be reused  
→ parse structured output: `SUMMARY / DETAILS / OCR / UNCERTAINTY`  
→ quality score  
→ optional retry (only if weak)  
→ optional OCR-only pass (only if user asks for text and OCR missing)  
→ optional verifier pass (recommended default: only on low-quality/risky outputs)  
→ classify meta type: `photo | document | graph`  
→ remove the raw images, inject into context (system):
- `VISION_META`
- `VISION ANALYSIS`
- `VERIFIER RESULT`
- `VISION_NEEDS_FOLLOWUP: YES/NO`
- `VERIFIER_MISSING` (optional)

Main text LLM (unchanged)  
→ produces final answer (prefers clarification over guessing)

### Follow-up questions (later turns of the same chat)

Open WebUI sends the whole chat again with every message, so the image is still in the request when the user
asks about it later. The filter handles this in three steps:

1. **Remember.** Each analysis is stored in memory, keyed by the image itself (hash), together with the
   question it was made for.
2. **Reuse or look again.** A follow-up *without* a new image reuses the stored analysis if the question is
   the same. If the question is new, the vision model is asked about the earlier image again with the new
   question (`reask_earlier_images`, default: the newest earlier image, only within the last
   `reask_window_turns` user messages). This is what makes “and what colour is the background?” work even if
   the first description never mentioned the background. If that second call fails, the stored analysis is used.
   The look is skipped, and the stored analysis is used, when the [look tool](#5-tool--look-at-image-optional) is
   available to the model (it then looks again itself, only when it needs to, at one part of the picture) and when the
   message only says thanks or ok (`reask_with_look_tool`, `reask_skip_trivial`).
3. **Never leak.** The raw image is removed from every user message, so a text-only model never sees it.

The same image sent again with a *different* question is analysed again; with the same question it is served
from the memory.

The memory lives inside the Open WebUI process (default: 64 images, 24 h). After a restart it is empty, which
is harmless: the images come with the next request and are analysed again when needed.

### Optional follow-ups (pipes)

- Vision Follow-up Pipe:
  triggers when `VISION_NEEDS_FOLLOWUP=YES` (or missing list present),
  runs a targeted VLM query for missing elements and appends `VISION_FOLLOWUP_RESULT`.

- Graph Follow-up Pipe:
  triggers only when `VISION_META type=graph`,
  requests structure extraction (nodes, edges, labels, legend) with minimal interpretation,
  appends `GRAPH_FOLLOWUP_RESULT`.

### Safety rails (LowHW)

- `max_concurrent_sidecalls` (default 1)
- `max_output_tokens` cap (`num_predict`)
- injection trimming (`max_injected_chars`)
- follow-up cooldown + per-chat limit (anti-loop)
- `max_history_images` (default 3) and `reask_earlier_images` (default 1) bound the number of vision calls per request

---

## Requirements

- Open WebUI with Functions enabled
- Ollama (or an Ollama-compatible `/api/chat` endpoint) running locally or on LAN
- A vision-capable model available there (a VLM)

---

## Installation (recommended: suite approach)

### 1) Install the Filter
Open WebUI → Admin → Functions:
- Add Filter script: `filters/openwebui-vision-router-max-filter.py`
- Enable it, then choose **one** of:
  - **Attach it to the model(s) you want to enhance** (model settings → Filters), or
  - switch on **Global** (⋯ menu of the function). Natively vision-capable models are skipped automatically
    (see below), and you can exclude any other model with `skip_model_ids`.

Models whose ID (or base model ID) contains one of `native_vision_id_patterns` (default `minicpm-v,-vl,vision`)
are treated as natively vision-capable and are **not** touched, as is the configured `vision_model_id` itself
and, by default, pipe/manifold “models” (`skip_pipe_models`). If a text-only model has an ID that matches a
pattern, change the pattern list or it will be skipped.

### 2) Install optional Pipes
Add:
- `pipes/vision_followup_pipe.py`
- `pipes/graph_followup_pipe.py`

Pipes appear as separate selectable “models” in the UI.

### 3) Configure Valves (important)
At minimum:
- `ollama_base_url` (default: `http://localhost:11434`)
- `vision_model_id` (your VLM in Ollama)
- `openwebui_api_key` — only needed if your images are sent as file references that Open WebUI protects
  with authentication (recent Open WebUI versions). Generate it under User Settings → API Keys.

Recommended VLM baseline: **openbmb MiniCPM** (see Compatibility section).

### 4) Install the Vision Service (optional)
Run this on the machine that runs Open WebUI (inside the container, if Open WebUI runs in one). The filter looks for
the service at `http://127.0.0.1:8791`, so nothing has to be configured afterwards.

```bash
git clone https://github.com/cyberjaeger-coder/openwebui-vision-router-max-suite.git
cd openwebui-vision-router-max-suite
sudo ./install.sh --dry-run     # shows every step and changes nothing
sudo ./install.sh               # installs, or updates; safe to run again
```

Without a clone, `curl -fsSL https://raw.githubusercontent.com/cyberjaeger-coder/openwebui-vision-router-max-suite/main/install.sh | sudo bash`
downloads the source itself (`--ref` picks another branch or tag, `--from DIR` uses a checkout).

What the installer does, in this order, and what it needs:
- Checks the machine first: Linux, a free-space check (it wants 1.2 GB free), a RAM warning below 900 MB, Python 3.10 or
  newer or [`uv`](https://docs.astral.sh/uv/). It refuses a folder that is not its own.
- Builds a **private Python environment** with the analysis packages (about 550 MB; nothing is installed into the system
  Python or into Open WebUI), fetches the OCR models (13 MB, SHA-256 verified), creates the account `vrm-vision` and
  the folders below, writes the systemd unit `vrm-vision` and starts it.
- **Tests the service** with a picture of its own (it must read the words) and, **if that fails, puts everything back**:
  a failed update restores the previous version and leaves it running; a failed first installation removes the unit.
- Needs internet access for PyPI and GitHub while it runs, not afterwards.

| What | Where (default) |
|---|---|
| Program and private environment | `/opt/vrm-vision` |
| Stored analyses (SQLite, mode 0600) | `/var/lib/vrm-vision` |
| Settings (port, `VRM_*` variables), created once | `/etc/vrm-vision/vrm-vision.env` |
| systemd unit | `/etc/systemd/system/vrm-vision.service` |

`--no-systemd` installs under your own account and prints the command that starts the service; `--prefix`,
`--state-dir`, `--port` and `--user` change the defaults. `--status-host ADDR` (and `--status-port N`; in the settings file
they are `VRM_STATUS_HOST` and `VRM_STATUS_PORT`) switch on a second,
read-only address for a monitor on another machine: `GET /health` and `GET /status` only, with a key per client made by
`python3 -m vrm_structure.clients add NAME` (see `tools/vrm_structure/README.md`); it is off unless you ask for it. Remove it with `sudo ./install.sh --uninstall` (stored analyses
stay; `--purge` removes them and the account as well). Check it with `curl http://127.0.0.1:8791/health` or by opening
`http://127.0.0.1:8791/` on that machine. This repeats the installer's own test:

```bash
PYTHONPATH=/opt/vrm-vision/app VRM_OCR_MODELS=/opt/vrm-vision/models \
  /opt/vrm-vision/venv/bin/python -m vrm_structure.selftest --url http://127.0.0.1:8791
```

Memory use, measured on the test pictures: about 35 MB right after the start, 0.4 to 0.65 GB resident once pictures have
been analysed, a peak of about 750 MB on the heaviest test picture. Plan for 1 GB of free RAM.

### 5) Install the look tool (optional, 0.7.0 or later)
Needs the filter 0.7.0 or later (it keeps the pictures and does the looking). Open WebUI → Workspace → Tools → **+**, paste
`openwebui_tools/look_at_image_tool.py` and save it with the id **`look_at_image`** (the filter's valve `look_tool_id` names this id;
change both if you use another). Then either
- switch it on per chat (the **+** menu of the message box → Tools → *Look at image*), or
- attach it to the text model (Workspace → Models → edit → Tools) to make it permanent.

The tool is private to the account that created it until you share it. The text model has to be able to call tools
(Open WebUI's *Function Calling*, `default` or `native`, both worked in the live tests; a model that cannot call tools simply
never uses it). With `look_hint = auto` the filter tells the model about the tool only when it is attached or switched on.

---

## Valves added in 0.5.0

| Valve | Default | Meaning |
|---|---|---|
| `history_images` | `analyze_missing` | Images of **earlier** messages: `analyze_missing` (reuse, analyse if unknown), `cached_only` (never start a vision call for old images), `off` (only strip them) |
| `max_history_images` | `3` | How many earlier images (newest first) are taken into account per request |
| `reask_earlier_images` | `1` | Follow-up with a new question: look at this many of the newest earlier images again (one extra vision call each). `0` = always reuse the stored analysis |
| `reask_window_turns` | `4` | Only images from the last N user messages are looked at again |
| `reask_with_look_tool` | off | When the look tool is attached to the model (or switched on in the chat) the automatic look at the whole picture with the new question is skipped, because the model looks again itself when it needs to. On = do both |
| `reask_skip_trivial` | on | No automatic look for a message that only thanks, agrees or greets ("thanks", "ok", "dzięki", "kiitos"; never with a question mark or a digit) |
| `cache_max_entries` | `64` | Size of the in-memory analysis store (`0` = off) |
| `cache_ttl_s` | `86400` | How long a stored analysis stays valid (`0` = until restart) |
| `annotate_stripped_images` | `true` | Leave `[IMAGE n attached …]` where an image was removed |
| `injection_position` | `before_last_user` | Where the analysis message goes; `first_system` merges it into the first system message (for chat templates that only allow a system message at the start) |
| `skip_model_ids` | *(empty)* | Comma-separated model IDs that bypass the filter |
| `native_vision_id_patterns` | `minicpm-v,-vl,vision` | Substrings that mark a model as natively vision-capable (bypassed) |
| `skip_pipe_models` | `true` | Bypass pipe/manifold “models” |
| `openwebui_api_key` | *(empty)* | API key for authenticated file downloads |
| `debug_log` | `false` | Extra structural log lines (counts and roles only) |

Every request that contains images writes one log line with counts only, never content:

```
vision-router: model=<id> images=N current=N history=N cache_hits=N analyzed_now=N errors=N unreadable=N reasked=N
```

An image that has to be shrunk adds one more line with its sizes.

## Valves added in 0.7.0

| Valve | Default | Meaning |
|---|---|---|
| `look_enabled` | on | Keep the pictures of each chat in memory (this process only, never on disk or in the log) so that the [look tool](#5-tool--look-at-image-optional) can look at them again. Without the tool installed nothing else happens |
| `look_hint` | `auto` | Tell the main model that it can look again, with picture numbers and sizes. `auto` only when the tool is attached to the model or switched on in the chat, `on` always, `off` never |
| `look_tool_id` | `look_at_image` | The tool's id in Open WebUI; `look_hint = auto` uses it to see that the tool is attached |
| `look_store_ttl_s` | `1800` | How long the pictures of a chat stay in memory after its last request or look |
| `look_store_max_mb` | `64` | Memory limit for the stored pictures of all chats together; least recently used chats go first |
| `look_max_calls` | `4` | Most looks per answer of the main model (`0` = no limit) |
| `look_timeout_s` | `120` | Timeout of one look |
| `look_max_chars` | `3000` | Longest text one look returns to the main model |
| `look_min_side` | `640` | A cut-out whose long side is shorter than this is scaled up before the vision model sees it (`0` = never) |
| `look_margin_pct` | `5` | Margin around a cut-out, in percent of its size, so that text at its edge is not cut in half |
| `look_measure` | `auto` | For a cut-out also ask the Vision Service (when installed) for measured facts; `off` = never |
| `look_prompt` | *(built in)* | Prompt for the vision model when it looks for the main model |

## Valves added in 0.6.0

| Valve | Default | Meaning |
|---|---|---|
| `vision_service_url` | `auto` | `auto`: look for the [Vision Service](#4-vision-service-optional) at `http://127.0.0.1:8791` (a `GET /health` at most once a minute while it is absent); use it when found, say nothing when not. `off` or empty: never use it. A web address, for example `http://192.168.1.5:8791`: always use that service and report it when it fails. Not used in `multi_image_strategy = block` |
| `vision_service_timeout_s` | `900` | How long to wait for the service to analyse one image (it may queue behind other images). After that the image is reported as not analysed |
| `structure_timeout_s` | `60` | Timeout of one pixel-analysis request, for an older service that only does the pixel analysis while this filter makes the vision calls |
| `structure_max_crops` | `3` | Most cut-out drawings per image that the vision model looks at (one extra vision call each). `0` = report only, no extra calls |
| `structure_max_chars` | `12000` | Longest pixel-analysis report injected for one image; longer ones are cut with a note |
| `structure_crop_prompt` | *(built in)* | Prompt for the vision model when it looks at one cut-out drawing |

How the filter and the service divide the work, depending on what it finds:

| Found at the address | The filter |
|---|---|
| nothing, or `off` | does the whole analysis itself, exactly as in 0.5.x |
| a service that only does pixel analysis (protocol 1) | does the vision calls itself and adds the pixel report; the two run side by side, so the report adds no waiting time |
| a service with whole-image analysis (protocol 2, what `install.sh` installs) | hands the image over and takes the finished analysis, with its status lines (queue place, "analysing…") passed on; if the service fails at once, it falls back to analysing locally and logs a warning |

A service that answered once is trusted for ten minutes at a time and is never "forgotten": if it fails later, the main
model is told (`IMAGE STRUCTURE ANALYSIS FAILED (…)`, never silent) and that analysis is not stored. Valves whose names
contain `key`, `token`, `secret` or `password` (for example `openwebui_api_key`) are never sent to the service.

In addition to the 0.5.0 log line (counts only, as always) the filter writes one INFO line per service call and, while
no service is found, one line per minute. Never content, file names or image data.

## Valves added in 0.5.2

| Valve | Default | Meaning |
|---|---|---|
| `shrink_large_images` | on | Re-encode an image above `max_image_bytes` as JPEG (and scale it down if needed) before the vision call. Needs Pillow, which Open WebUI ships |
| `max_image_bytes` | `700000` | Picture bytes (before base64) per vision request; in block mode its images share it. A gateway with a 1 MiB body limit refuses about 780 KB of picture with HTTP 413. `0` = no limit |

The analysis is stored under the original image, so the same picture is still a cache hit.

## Valves added in 0.5.1

| Valve | Default | Meaning |
|---|---|---|
| `max_output_tokens` | `2000` | Output cap (`num_predict`) of one vision call. Was `650` before 0.5.1 |
| `max_output_tokens_retry` | `4000` | Cap for the one automatic retry when the first answer was empty or cut off |
| `vision_thinking` | `auto` | `auto`: backend default, and `think: false` for the retry; `off`: always `think: false`; `default`: never send `think` |

If the vision model is a **reasoning model**, its thinking counts against the output cap. On a dense page that can
use the whole budget and leave an empty answer. The filter notices this (empty answer, stop reason `length`),
retries once with thinking off and the larger cap, and remembers what worked for as long as the process runs.
If the answer is still empty the main model is told that the analysis failed, so it does not guess.

---

## Example valve configuration (starter)

> Names may vary slightly by version — use this as guidance.

```yaml
ollama_base_url: "http://localhost:11434"
vision_model_id: "minicpm-v-2_6"   # example
language_preset: "auto"           # or "en", "pl", "de", "fr", "es", "it"

# Optional: resolve image URLs / file IDs
resolve_image_urls: true
openwebui_base_url: "http://localhost:8080"

multi_image_strategy: "last"      # recommended for LowHW
max_concurrent_sidecalls: 1
max_output_tokens: 2000          # default; dense diagrams and tables need 1000+ (LowHW: 800)
max_injected_chars: 12000

enable_vision_retry: true
enable_ocr_focus_pass: true
verifier_mode: "on_low_quality"   # "never" | "on_low_quality" | "always"
vision_timeout_s: 90
```

## Recommended valve presets

### Preset A — LowHW (consumer-grade, small models)
Use this if you run small LLM/VLMs and want to avoid overload.

- `max_concurrent_sidecalls = 1`
- `vision_timeout_s = 60–90`
- `max_output_tokens = 800` (dense tables and diagrams may be cut off; such answers are marked as truncated)
- `vision_thinking = "off"` if your vision model is a reasoning model
- `multi_image_strategy = "last"`
- `enable_vision_retry = false` (or `true` if you accept extra compute)
- `enable_ocr_focus_pass = true` (only triggers when the user asks for text and OCR is missing)
- `verifier_mode = "on_low_quality"` (or `never` for max speed)
- `max_injected_chars = 8000–12000`
- `reask_earlier_images = 0` (follow-ups reuse the stored analysis; no extra vision call)

### Preset B — Balanced (recommended default)
- `max_concurrent_sidecalls = 1`
- `vision_timeout_s = 90`
- `max_output_tokens = 2000`
- `multi_image_strategy = "last"`
- `enable_vision_retry = true`
- `enable_ocr_focus_pass = true`
- `verifier_mode = "on_low_quality"`
- `max_injected_chars = 12000`
- `reask_earlier_images = 1`

### Preset C — MaxAccuracy (power users)
- `max_concurrent_sidecalls = 1–2` (only if your hardware can handle it)
- `vision_timeout_s = 120`
- `max_output_tokens = 3000`
- `max_output_tokens_retry = 6000`
- `multi_image_strategy = "sequential"` (only if you routinely send multiple relevant images)
- `enable_vision_retry = true`
- `enable_ocr_focus_pass = true`
- `verifier_mode = "always"`
- `max_injected_chars = 16000–24000`
- `reask_earlier_images = 2`

---

## Known limits

- The text model sees a **description** of the image, not the image. Details the vision model did not
  mention cannot be recovered by the text model; that is why follow-ups with a new question look at the
  image again (`reask_earlier_images`).
- Every vision call costs time. With a CPU-only vision model a call can take tens of seconds; a follow-up with
  a new question therefore takes about as long as the first question. Use `reask_earlier_images = 0` if you
  prefer speed, or attach the look tool to the model: the automatic look is then skipped and the model looks at
  one part of the picture (a few seconds) only when it needs to.
- The analysis store is in memory only (see above) unless the Vision Service is installed: it keeps finished analyses
  in a file for 30 days (`VRM_CACHE=off` in its settings file keeps them in memory instead).
- The pixel analysis measures what has a clear shape: boxes, tables with lines, arrows, labelled block arrows,
  vertical lines, text. Not covered yet: leader lines and callouts of anatomy drawings (which label points at which
  part), rotated pages, handwriting, tables without lines, white text on coloured pills, and user-interface
  screenshots beyond text lines with their positions. What a drawing *depicts* still comes from the vision model,
  which can be wrong about it. The measured scores (see above) come from clean synthetic pictures and from three real
  diagrams used while building it; real scans and photos will score lower.
- `multi_image_strategy = block` and the two follow-up pipes do not use the service.
- Photographs of screens and pages (letters under about 12 px high) read worse than clean pictures: the Vision Service reads the text
  region a second time from an enlarged copy and does not look for arrows or drawings in a photograph or a page of text. In the
  one real test about 65 % of the words reached the text model (the first reading gave under 1 %); digits, punctuation and
  look-alike letters stay the least reliable, and strong perspective or blur is not undone. Send the original photo, not a
  screenshot of it, and keep the text as large in the frame as you can.
- The look tool depends on the text model calling it: a model that does not call tools never uses it, and a small model may
  write vague questions (the answer quality of a look is bounded by the vision model, the measured facts of a cut-out help
  most). The tool switch in the chat's "+" menu is not kept across a page reload in the tested Open WebUI build; attach the
  tool to the model for a permanent setting.
- Dense diagrams and tables are the hard case. Structure usually survives, but the exact wording of small text is
  limited by the size of the vision model: a small model misreads letters (accents, similar-looking words) and may
  invent words in crowded boxes. For exact quotes, compare against the original or use a larger vision model.
- The status lines the filter emits (“Vision analysis…”, “Earlier image analysis reused…”) travel through
  Open WebUI's websocket. If the websocket does not connect in your deployment (for example behind a reverse
  proxy that does not forward upgrade requests), you will not see them; the filter itself is not affected.

---

## Troubleshooting

### “Nothing happens when I upload images”
- Make sure the Filter is enabled and either attached to the model you are using or set to Global.
- Check that the model is not skipped: its ID (or base model ID) must not match `skip_model_ids` or
  `native_vision_id_patterns`, and it must not be a pipe model while `skip_pipe_models` is on.
- Confirm your message actually contains images (some clients can strip image fields).
- Look for the `vision-router:` line in the Open WebUI log.

### “image input is not supported … provide the mmproj” (HTTP 500) or “request exceeds the available context size” (HTTP 400)
- A raw image reached a text-only model. With version 0.5.0 this happens only if the filter is not active
  for that model (not attached, not Global, or skipped by a pattern or list). Versions before 0.5.0 looked
  only at the newest message, so a later text-only follow-up carried the old image along.

### “VISION ANALYSIS FAILED” appears in answers
- The vision backend could not be reached or returned an error. Check `ollama_base_url`, `vision_model_id`
  and that the model is loaded. Server errors and connection errors are retried automatically; client errors
  (HTTP 4xx, e.g. a wrong model name) are not.

### `VISION ANALYSIS FAILED … HTTP 413`
- The vision backend, or a gateway in front of it, refuses large request bodies (base64 makes a picture a third bigger). Since 0.5.2 the filter shrinks images above `max_image_bytes` itself. If you still see it: check that Pillow can be imported in the Open WebUI environment, lower `max_image_bytes`, or raise the request size limit of the backend (aiohttp: `web.Application(client_max_size=...)`).

### “The answer says the vision analysis is empty” or `VISION ANALYSIS FAILED … empty answer`
- Typical for a reasoning vision model on a dense image: the thinking used the whole `max_output_tokens` budget. Since 0.5.1 the filter retries once with thinking off and a larger cap; if that also fails, raise
  `max_output_tokens_retry` or set `vision_thinking = off`.
- If your Ollama-compatible endpoint is a shim in front of llama.cpp, make it forward `think: false` as
  `chat_template_kwargs: {"enable_thinking": false}`; otherwise only the larger budget helps, and calls take about
  three times as long.
- An answer ending in `[VISION OUTPUT TRUNCATED …]` hit the cap: raise `max_output_tokens`.

### The Vision Service is installed but the log says `no vision service at the default address`
- The filter looks for it at `http://127.0.0.1:8791`, **from the machine that runs Open WebUI**. Check from there:
  `curl http://127.0.0.1:8791/health` must answer `"ok": true`. If Open WebUI runs in a container and the service
  elsewhere, put the service's address into `vision_service_url`. The service has no login: start it on a
  non-loopback address (`VRM_HOST` in its settings file) only on a network you trust.
- `vision_service_url` must not be `off`. After the service starts, the filter finds it with the next request (it looks
  at most once a minute).
- `systemctl status vrm-vision` and `journalctl -u vrm-vision -n 50` show why it does not start. Running
  `sudo ./install.sh` again reuses the environment it built, reinstalls the program and tests it.

### `IMAGE STRUCTURE ANALYSIS FAILED (…)` appears in answers
- The service answered before and does not now (stopped, restarted, out of memory, or it refused the picture: more than
  100 megapixels, or more than 24 MiB). The main model is told, and the analysis is not stored, so sending the picture
  again tries again. `http://127.0.0.1:8791/` shows the counters and `journalctl -u vrm-vision` the reason.

### `install.sh` stops with “putting everything back” or “not enough free space”
- It needs about 1.2 GB free where `--prefix` points (the environment alone is about 550 MB), internet access to PyPI
  and GitHub, and Python 3.10 or newer or `uv`. When the self-test fails, the script prints the service's last log
  lines, undoes what this run changed (a failed update starts the previous version again and says so) and keeps the files
  it downloaded under its own folder, so that a second try is quick. `--dry-run` shows the steps without changing anything.
- “cannot be run by an account without special rights”: the Python the environment was built on sits in a private folder
  (typically one that `uv` fetched into `/root` for another program), and the service account cannot start it
  (`journalctl -u vrm-vision` shows “Permission denied”, status 203/EXEC). The installer keeps the Pythons it has to fetch
  under its own folder and uses the system's Python 3.10 or newer when there is one; if it still stops with this message, run
  it again with `--python /usr/bin/python3` (or any other Python 3.10+ that every account can run). An environment left by the
  failed try is built again automatically.

### `LOOK FAILED: no picture of this chat is available`
- The tool found no picture for this user and chat: none was sent in this chat, the Open WebUI process was restarted, the
  pictures are older than `look_store_ttl_s`, or `look_enabled` is off. Send the picture again. Pictures are never shared
  between chats or users, and nothing is kept for a request without a user id and a chat id.

### `LOOK FAILED: the Vision Router MAX filter (version 0.7.0 or later) has not handled a picture …`
- The filter is older than 0.7.0, is not active for this model, or has not seen a picture since Open WebUI started. Update or
  enable the filter and send the picture again.

### The model never calls the look tool
- Check that the tool is switched on in the chat or attached to the model, that the model can call tools (Function Calling),
  and that the system message of the request contains a `LOOK TOOL:` note (`look_hint`).

### “Follow-up answers are vague or say the details are missing”
- Keep `reask_earlier_images` at 1 or higher so a new question is put to the vision model again, and check
  that the image was sent within the last `reask_window_turns` user messages.

### “Timeout / slow responses”
- Increase `vision_timeout_s` / `per_image_timeout_s`
- Lower `max_output_tokens`
- Use Preset A (LowHW)
- Confirm Ollama/VLM is running and not memory-swapping

### “My main LLM gets slow after injection”
- Reduce `max_injected_chars`
- Set `verifier_mode = on_low_quality` or `never`

### “Graph pipe runs on non-graphs”
- Ensure the Graph Follow-up Pipe triggers only when `VISION_META type=graph`
- Keep graph classification conservative in the Filter

---

## Development

The module has no dependency on Open WebUI itself, so it can be tested offline. The tests need only Python 3
and `pydantic`; a tiny fake Ollama server runs on `127.0.0.1`.

```bash
python3 -m unittest discover -s tests -v
```

That covers the filter, the Vision Service endpoints (with a fake vision model and a canned pixel analysis), the
read-only status address with its client keys (real sockets on 127.0.0.1), the benchmark helpers in `tools/bench/` and
`install.sh` (the real script runs in a temporary folder with stand-ins for `systemctl`, `uv`, `useradd` and `curl`;
nothing is downloaded or installed). The tests of the pixel analysis itself (`tests/test_structure.py`) draw their own
pictures and need numpy, OpenCV and scikit-image: `pip install -r tools/vrm_structure/requirements.txt` (without them that
file is skipped). `shellcheck -S style install.sh` and `black --check filters tests tools/vrm_structure` are clean.

See [`CLAUDE.md`](CLAUDE.md) for the release checklist, design rules and the improvement backlog, and
[`VERSIONING.md`](VERSIONING.md) for the version policy.

## Repository layout

```text
filters/   openwebui-vision-router-max-filter.py
pipes/     vision_followup_pipe.py, graph_followup_pipe.py
tools/     vrm_structure/   the Vision Service and the pixel analysis behind it (its own README)
           bench/           ab_think.py and ab_eyes.py: A/B runs of the vision model's thinking, and of vision and OCR
                            models, on the same pictures through the Vision Service
           ocr_blocks_prototype.py   prototype only, not used by the filter
openwebui_tools/   look_at_image_tool.py   the look tool: a thin hand-over to the filter, which keeps the pictures
install.sh                  installs, updates or removes the Vision Service
tests/     test_filter.py, test_look.py, test_service.py, test_install.py, test_status.py, test_bench.py,
           test_structure.py (+ structure_images.py)
dist/      RELEASE_INFO.txt
CHANGELOG.md  CLAUDE.md  LICENSE  NOTICE  README.md  VERSION  VERSIONING.md
```

---

## Provenance

This project is inspired by the Open WebUI community concept of dynamic vision routing (image detection + routing).
This suite is an independent implementation that extends the idea with quality gating, OCR-only fallback, verifier pass,
EU language presets, and follow-up pipes.

## Credits

- cyberjaeger (author)
- ChatGPT (OpenAI) — implementation assistance
- Inspired by the Open WebUI community concept of dynamic vision routing

## Support

If this suite helps you, you can support development on Ko-fi:
https://ko-fi.com/cyberjaeger

## License

MPL-2.0 (see LICENSE)
