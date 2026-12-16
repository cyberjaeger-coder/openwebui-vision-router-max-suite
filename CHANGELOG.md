# Changelog
All notable changes to this project will be documented in this file.

## [Unreleased]
### Added
- `tools/vrm_structure/`: layered pixel analysis of diagrams, tables and drawings, so that the text model gets exact
  facts instead of a vision model's guesses: OCR text with positions (PP-OCRv5, CPU), boxes with their text,
  arrow-anchored connections (a tree), tables with row and column spans, process columns, per-word text colours,
  labelled block arrows (letter, colour, direction) with the solid or dashed line they touch, and picture regions cut
  out as crops for the vision model. Measured on 32 synthetic pictures nobody tuned on: 344 of 349 facts (98.6 %);
  on three real diagrams (in-sample) 77 of 77. See its README for the caveats and the known limits. It needs numpy,
  OpenCV, scikit-image and rapidocr, none of which the filter itself requires, and **the filter does not use it yet**.
- `tests/test_structure.py` (11 tests, about one second) with `tests/structure_images.py` (pictures drawn with
  OpenCV, OCR lines passed in by hand); skipped when numpy, OpenCV or scikit-image are missing.

### Changed
- (add behavior changes here)

### Fixed
- (add bug fixes here)

---

## [0.5.2] - 2026-12-16
Fix release: large pictures no longer fail with HTTP 413.

### Fixed
- **Images above about 0.8 MB failed with `HTTP 413`.** The gateway in front of the vision model was an aiohttp
  server with its default request limit of 1 MiB, and a base64-encoded photo or full-screen screenshot is often
  larger. The filter reported the failure honestly (`VISION ANALYSIS FAILED ... do not guess`) but could not
  analyse the picture. Now an image above `max_image_bytes` (default 700,000 bytes) is re-encoded as JPEG before
  the call: at full resolution while the quality can still go down (88, then 76), then scaled down in a few
  steps. Transparency is composited on white and the EXIF rotation is applied. The analysis is still stored
  under the original image, so the same picture is a cache hit. Needs Pillow (Open WebUI ships it); without it,
  or when an image cannot be brought under the budget, the original is sent as before.
- A refused request (HTTP 413) now ends with a hint naming the remedies, so the text model can tell the user.

### Added
- Valves `shrink_large_images` (default on) and `max_image_bytes` (default 700000, `0` = no limit). In block
  mode the budget is shared by the images of one request.
- One extra log line, only when an image is shrunk: `vision-router: shrank an image from N to M bytes (budget B)`.
- 12 tests (77 in total); the ones that need Pillow are skipped where it is missing.

### Known
- The two follow-up pipes do not shrink images yet.

---

## [0.5.1] - 2026-12-16
Fix release: dense diagrams and tables no longer end in an empty analysis.

### Fixed
- **An empty vision answer was accepted as a valid analysis.** A vision model that "thinks" (a reasoning
  VLM, e.g. MiniCPM-V 4.6 served by llama.cpp) can spend the whole `num_predict` budget on reasoning and
  return an empty answer text with stop reason `length`. The filter treated that as success, injected an
  empty analysis, stored it, and the text model answered that nothing was readable. Now an empty or cut-off
  answer triggers one automatic retry with thinking off (`think: false`) and a larger budget
  (`max_output_tokens_retry`). If the answer is still empty, the main model is told
  `VISION ANALYSIS FAILED ... do not guess` and nothing is stored.
- An answer that stopped at the output cap is marked `[VISION OUTPUT TRUNCATED ...]` so the text model does
  not present a cut-off description as complete.
- An OCR-only pass that returned nothing (or an error) is no longer attached, and `VISION_META` no longer
  reports `ocr_present: yes` for it.
- The in-memory analysis store never serves an entry with empty text, and ignores entries written by
  earlier versions (cache format 2), so analyses that were stored empty by 0.5.0 are not reused.

### Added
- Valve `vision_thinking` (`auto` | `off` | `default`): `auto` keeps the backend default and switches
  thinking off for the retry; `off` always sends `think: false`; `default` never sends it. A backend that
  rejects the field with HTTP 400 (Ollama for models that cannot think) is remembered and not asked again.
- Valve `max_output_tokens_retry` (default 4000).
- The process remembers per backend and model that the larger budget was needed, so later calls do not
  repeat the failed first attempt (memory only; empty after a restart).
- 12 offline tests (64 in total).

### Changed
- `max_output_tokens` default 650 -> 2000. A dense one-page diagram needed about 1000 tokens with thinking
  off and about 3000 with thinking on; simple photos stop early, so the higher cap costs nothing there.

### Known
- The experimental pipes keep their own 650-token calls and do not have the new handling.
- A shim that translates Ollama requests into llama.cpp's OpenAI endpoint should forward `think: false` as
  `chat_template_kwargs: {"enable_thinking": false}`. Without it the retry still works, but only through
  the larger budget (slower).

## [0.5.0] - 2026-12-16
Follow-up release: the filter now handles the whole conversation, not just the newest message.

### Fixed
- **Images from earlier messages reached the text model.** Open WebUI resends the complete chat on every
  turn, but the filter only looked at the newest user message. After one image, every later text-only
  message carried that image to the main model again. Depending on the backend this ended in
  `image input is not supported … provide the mmproj` (HTTP 500), or in `request exceeds the available
  context size` (HTTP 400) when the request was routed to a small-context model. Every user message is
  now inspected, analysed once and stripped.
- Only real images count as images. Documents in `files` (PDF, text, …) are no longer analysed as images
  or removed from the message.
- Vision backend failures are no longer swallowed: the main model is told `VISION ANALYSIS FAILED … do
  not guess`, and failed analyses are never cached. Overload (HTTP 5xx) and connection errors are retried
  with back-off; client errors (HTTP 4xx) are not.
- A crash inside the router can no longer leak raw images to a text model (emergency strip + notice).
- Parsing: an empty `OCR:` section no longer swallows the following section, and headers such as
  `DETAILS (bullets):` are recognised.

### Added
- **Follow-up questions about earlier images.** Analyses are kept in a small in-memory cache (by image
  hash) and reused on later turns; images are numbered conversation-wide (`IMAGE 1`, `IMAGE 2`, …) and a
  short text marker is left where an image was removed.
- **Look again for a new question** (`reask_earlier_images`, `reask_window_turns`): a follow-up without a
  new image can ask the vision model about the earlier image again, because the first description may not
  mention what the user asks now. The stored analysis is reused for the same question, when the vision
  backend fails, and for images outside the window.
- **Question-aware reuse for the newest message:** the same image sent again with a different question is
  analysed again instead of being served from the cache.
- **Safe to use as a Global filter:** `skip_model_ids`, `native_vision_id_patterns` (natively
  vision-capable models are bypassed) and `skip_pipe_models`.
- New valves: `history_images`, `max_history_images`, `reask_earlier_images`, `reask_window_turns`,
  `cache_max_entries`, `cache_ttl_s`, `annotate_stripped_images`, `injection_position`,
  `skip_model_ids`, `native_vision_id_patterns`, `skip_pipe_models`, `openwebui_api_key`, `debug_log`.
- One log line per request, counts only (never message or image content):
  `vision-router: model=… images=N current=N history=N cache_hits=N analyzed_now=N errors=N unreadable=N reasked=N`
- Offline test suite in `tests/` (52 tests, standard library only; a fake Ollama server on `127.0.0.1`).
- `CLAUDE.md`: developer notes (commands, release checklist, design rules, improvement backlog).

### Changed
- Includes the changes that ran as unreleased builds 0.4.2–0.4.6: no import from `open_webui.utils.misc`
  (the module now loads outside Open WebUI, which is what makes the tests possible),
  `openwebui_api_key` for authenticated file downloads, retry with back-off on backend errors.
- The analysis block is injected once per request as a single system message (before the last user message
  by default; `injection_position = first_system` merges it into the first system message).
- README rewritten: installation as attached or Global filter, follow-up behaviour, troubleshooting, and
  repaired formatting (unclosed code block, stray tags).
- The two follow-up pipes only received a version bump (not changed, not re-validated in this release).
  They read images from the message list they receive; the filter skips pipe "models" by default
  (`skip_pipe_models`), so they get the original messages.

---

## [0.3.9] - 2026-01-08
### Added
- Low-hardware safeguards: token cap, injection trimming, concurrency limiting.
- EU language support via language preset (auto/en/pl/de/fr/es/it).
- Stable marker contract for suite interoperability:
  - VISION_META
  - VISION_NEEDS_FOLLOWUP
  - VERIFIER_MISSING

### Changed
- Default `ollama_base_url` to `http://localhost:11434` for portability.
- Verifier behavior tuned for limited hardware (recommended: conditional).

### Fixed
- Multi-image stability fixes.
- Async safety (avoid blocking the event loop).
- Follow-up pipes compatibility with injected markers.
