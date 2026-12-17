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

---

## Valves added in 0.5.0

| Valve | Default | Meaning |
|---|---|---|
| `history_images` | `analyze_missing` | Images of **earlier** messages: `analyze_missing` (reuse, analyse if unknown), `cached_only` (never start a vision call for old images), `off` (only strip them) |
| `max_history_images` | `3` | How many earlier images (newest first) are taken into account per request |
| `reask_earlier_images` | `1` | Follow-up with a new question: look at this many of the newest earlier images again (one extra vision call each). `0` = always reuse the stored analysis |
| `reask_window_turns` | `4` | Only images from the last N user messages are looked at again |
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
  prefer speed.
- The analysis store is in memory only (see above).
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

See [`CLAUDE.md`](CLAUDE.md) for the release checklist, design rules and the improvement backlog, and
[`VERSIONING.md`](VERSIONING.md) for the version policy.

## Repository layout

```text
filters/   openwebui-vision-router-max-filter.py
pipes/     vision_followup_pipe.py, graph_followup_pipe.py
tests/     test_filter.py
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
