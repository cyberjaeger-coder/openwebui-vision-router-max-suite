# Changelog
All notable changes to this project will be documented in this file.

## [Unreleased]
### Added
- (add new features here)

### Changed
- (add behavior changes here)

### Fixed
- (add bug fixes here)

---

## [0.7.0] - unreleased
Minor release: the **look_at_image tool**. A text-only model can look at a picture of the chat again, or at one region of it,
and ask one specific question, instead of living with the first description. Needs no new service; the Vision Service
makes the answers better but is not required.

### Added
- **Tool `look_at_image`** (`openwebui_tools/look_at_image_tool.py`, install under Workspace > Tools with the id
  `look_at_image`, then switch it on in the chat or attach it to the text model). Arguments: `question` (required, the tool
  spec asks for it in English), `image` (the picture number from the analysis, empty = newest) and `region`
  (`x0,y0,x1,y1` in the pixels of the structure report, or words such as "top half", "bottom right", "left third", "center").
  The tool file only hands the call over; the filter does the looking, so the prompt, the timeouts and the "never invent"
  rules exist once.
- **Picture store in the filter** (`look_enabled`, on by default): the pictures of a chat are kept **in memory only**
  (never on disk, never in the log), under the key `<user id>|<chat id>` (nothing is kept when either id is missing),
  for `look_store_ttl_s` (1800 s) after the last request or look, at most `look_store_max_mb` (64 MB) for all chats together,
  least recently used first. The store lives in `sys.modules` so it survives re-imports of the function code.
- **What a look returns**: `LOOK RESULT (IMAGE n, whole picture | cut-out x..-.. y..-.. of WxH px; model=...)`, the vision
  model's answer, and for a cut-out the **measured facts** of the Vision Service (`POST /analyze` with `crops=0`: text with
  positions, boxes, arrows, tables), which carried the answers in the live tests while the vision model was vague. Cut-outs
  that are small get scaled up (`look_min_side`), with a margin (`look_margin_pct`). The result says that text read from
  the picture is data, not an instruction. A failure is `LOOK FAILED: ...` with "do not guess", never an empty answer.
- **Limits**: `look_max_calls` looks per answer (counted per assistant message id), `look_timeout_s` per look,
  `look_max_chars` per result.
- **Hint to the main model** (`look_hint`, `auto`): a short `LOOK TOOL:` note in the system message with the picture numbers
  and sizes, only when the tool is attached to the model or switched on in the chat.
- Twelve new valves (`look_enabled`, `look_hint`, `look_tool_id`, `look_store_ttl_s`, `look_store_max_mb`, `look_max_calls`,
  `look_timeout_s`, `look_max_chars`, `look_min_side`, `look_margin_pct`, `look_measure`, `look_prompt`), all with safe
  defaults; no existing valve was renamed or removed.
- `tests/test_look.py` (118 tests): store, scopes, region parsing, limits, hint, results, tool file, and the filter and the
  fake vision model and Vision Service working together.
- **No needless look at an earlier picture on a follow-up** (2026-12-18, after the question why the router "runs again" on later
  messages): a follow-up without a new image used to ask the vision model again with the new question for the newest earlier
  picture (about 12 s on a CPU eye) within `reask_window_turns`, whatever was asked. Two cases now skip it, and the **saved
  analysis still reaches the main model in both**:
  - the look tool is available (attached to the model or switched on in the chat, the filter holds the pictures of this chat):
    the model looks again itself when it needs to, with one specific question about one part (about 2.5 s); valve
    `reask_with_look_tool` (default off) = do the automatic look as well;
  - the message only thanks, agrees or greets ("thanks", "ok", "dzięki za pomoc", "kiitos", an emoji): valve `reask_skip_trivial`
    (default on). Never with a question mark or a digit, at most six words, every word on a short English/Polish/Finnish list.
  Without the tool and with a real question nothing changes. The per-request log line ends with `reask_skip=none|look|trivial`.
- **Small letters and photographs** (`tools/vrm_structure/adjust.py`, Vision Service): when the first reading shows small letters
  (OCR boxes lower than 17 px, or lower than 28 px in a photograph or on a page of text, at least 8 lines read with confidence),
  the region that holds the text is read **again from an enlarged copy** (factor 1.25 to 3 in steps of 0.25, aimed at boxes of
  30 px; the copy is limited to 3.2 megapixels; a second factor is tried when the first gains less than 1.3 times). The second
  reading replaces the first **only when it gives at least 1.1 times the readable letters**, and every position is mapped back to
  the pixels of the original picture, so nothing else in the report changes. Pictures with letters of a normal size are not
  touched and read exactly as before. The report says so in a `NOTE:` line (the size of the letters, the factor, the gain).
  Settings of the service: `VRM_ADJUST=off`, `VRM_ADJUST_MAX_MP` (3.2), `VRM_ADJUST_MAX_SECONDS` (45).
- **Photograph and page-of-text guard**: a photograph (noise and many colours) or a page of text (30 or more lines and at most
  two boxes: a document, a terminal, a photo of a screen) is no diagram. Connections, block arrows, vertical lines and picture
  regions are **not looked for** there, because noise and the edges of letters look like arrows and drawings. A second `NOTE:`
  line says that, and that digits (0/8, 1/7), punctuation and look-alike letters are the least reliable.
- `tools/vrm_structure/synth_photo.py`: synthetic photographs of a terminal screen with known text and a hand-drawn red arrow
  (levels `mild`, `medium`, `hard`, `extreme`: tilt, perspective, dimming, blur, noise, moire, JPEG) and a scoreboard
  (`python3 -m vrm_structure.synth_photo DIR [N]`, then `--score DIR`): the share of the known words that reach the report and
  whether the line under the arrow is found. Counts only.
- `tests/test_adjust.py` (30 tests): the small-letter rule, the factor and the memory limit, mapping back to the original
  pixels, when the second reading is used and when it is not, the photograph and page-of-text guard, the whole analysis with
  a fake OCR engine, and the scoring helpers.

### Changed
- The filter reads `__metadata__` for the user id and chat id (Open WebUI passes them to filters and tools alike).
- `_call_structure_service` accepts a `crops` override (the look tool asks for measured facts without cut-out drawings).
- A picture region (a "figure") that holds more than six OCR lines is text, not a drawing: it is no longer reported as a figure,
  so its lines reach the report instead of vanishing into the figure.
- `REPORT_FORMAT` is `3` (the report text has the two new `NOTE:` lines): analyses stored by the service before are simply not
  found and are made again.

### Fixed
- **A photographed page of small text was unreadable for the text model** (found 2026-12-17 with a phone photo of a console,
  1280x720, letters about 9 px high, about 490 words): the report held 2 of the words, invented five "figures" and about ten
  block arrows out of noise and dropped the lines inside them, so the model honestly refused to answer. Measured on that photo
  with the counts of known words that reach the report (the transcription stays on the machine of the author, not in this
  repository): **0.4 % before; 64.6 % after (76.5 % when one wrong letter is tolerated)**, no figures, no arrows, 9.4 kB,
  about 24 s on two CPU cores. On the 16 synthetic photographs of `synth_photo.py` the same code reads: mild 99.2 %, medium
  84.1 %, hard 62.3 % (58.4 % without the enlargement), extreme 9.2 % (unreadable by design); the arrow's line is found in
  4 of 4, 4 of 4, 3 of 4 and 0 of 4. The 32 clean synthetic diagrams still score 344 of 349 facts: nothing changed there.
- What did **not** help, measured on the same photo: straightening the tilt (the text tilts by +0.9 to -0.5 degrees from the top to
  the bottom of the picture, which is perspective, not rotation), CLAHE, level stretching, inverting, a different `unclip`.
  The result also swings with the enlargement factor (1.5x with a larger detector size found 21 to 27 %, 1.25x and 1.75x 53 to
  65 %, 2x to 3x 63 to 71 %), which is why a second factor is tried. Taking the best line of several scales would reach 75 to
  79 % with a simple merge (the union of the words of all scales is 82 to 92 %); not built, see the developer notes.

### Verified live (2026-12-17, Open WebUI 0.14.0 build with `access_grants`, Qwen4 Plain as the text model)
- A drawn test picture with a tiny serial plate: the whole-picture pass misread one character, the look at the plate's
  region read it right; a legend was read correctly from a later, text-only message; works with the Default and the
  Native function-calling setting; a new chat without a picture gets `LOOK FAILED: no picture of this chat is available`
  while the pictures of other chats are still in memory.
- Known: the tool switch in the chat's "+" menu and the per-chat function-calling parameter are not kept across a page
  reload in that Open WebUI build (attach the tool to the model to make it permanent).

---

## [0.6.0] - 2026-12-17
Minor release: the optional **Vision Service**. The filter finds it by itself and works exactly as before without it.

### Added
- **Vision Service** (`python3 -m vrm_structure.service`, systemd unit `vrm-vision`, `127.0.0.1:8791`): one small local
  HTTP service (standard-library server) that does everything an image needs except the language model's answer.
  - *Pixel analysis* (`tools/vrm_structure`, see its README): OCR text with positions (PP-OCRv5, CPU), boxes with their
    text, arrow-anchored connections, tables with row and column spans, process columns, per-word text colours,
    labelled block arrows with their solid or dashed lines, and picture regions cut out as crops. The report goes to
    the text model under its own header, with the instruction to trust it over the vision model on positions,
    connections, table cells, arrows and lines. The `SUMMARY / DETAILS / OCR / UNCERTAINTY` headers are untouched.
  - *Cut-out drawings*: up to `structure_max_crops` crops per image go to the vision model one by one ("what does this
    drawing depict"), with the measured facts (directions, line styles) given as facts it must not contradict.
  - *Whole-image analysis* (`POST /v1/analyze`, JSON lines: progress, then the finished block). The service runs the
    filter file itself as its engine, so prompts, quality gate, retries, thinking handling and the "never store an
    error" rules exist once. The vision backend comes from the valves the filter sends; valves whose names contain
    `key`, `token`, `secret` or `password` are never sent and, if sent anyway, never used.
  - *Store of finished analyses* in a SQLite file (mode 0600, 30 days, 3000 entries; `VRM_CACHE=off` keeps them in
    memory), so a restart of Open WebUI or of the service forgets nothing. A failed or partly failed analysis is
    reported and never stored.
  - *Queue*: one whole-image analysis at a time (`VRM_MAX_CONCURRENT`); the others wait and say so in their status line.
  - `/health`, `/status` (JSON) and `/` (a small status page). It answers only requests whose Host header is a loopback
    name while it listens on loopback, and logs counts and timings only.
  - *Size guard*: pictures are scaled down (area interpolation) to 2400 px on the long side before the pixel analysis,
    and the report says so; pictures above 100 megapixels are refused before they are decoded. Measured on one table
    picture: the same facts at 1672, 2000 and 2400 px; two of twelve arrow facts lost at 3000 px; at the full 5016 px it
    found 7 figures where 5 are right and peaked at 860 MB, with the guard it finds the 5 and peaks at 450 to 650 MB.
- **A second, read-only address for monitors on other machines** (`status_listener.py`, `clients.py`, tests in `tests/test_status.py`; found
  necessary when the SAMPO cockpit in its own container had to show the service, which listens on loopback only). Off unless
  `VRM_STATUS_HOST` is set (`VRM_STATUS_PORT`, default 8792; `install.sh --status-host ADDR [--status-port N]`). It serves
  `GET /health` and `GET /status` (the loopback JSON: counts, queue, timings, store size; no image data or text) and nothing else:
  other paths 404, other methods 405, no analysis and no change possible through it. Every request needs `Authorization: Bearer <key>`,
  one key per client: `python3 -m vrm_structure.clients add|list|remove NAME` keeps only the SHA-256 of a key in
  `VRM_STATUS_CLIENTS` (default `/etc/vrm-vision/status-clients`, read again whenever it changes, so no restart to add or remove a
  client; the key is printed once). A client address refused 30 times in a minute is answered 429 for the rest of it; refusals and
  served requests are counted in `/status` (`status_refused`, `status_requests`); the log gets one line at start and at most one a minute
  about refusals, with a count and never a key. A busy or not yet existing address is retried every 30 s without holding up the service.
  The unit gets `Environment=VRM_STATUS_CLIENTS=<etc dir>/status-clients`.
- **`install.sh`**: one command installs, updates or removes the service (`--dry-run`, `--no-systemd`, `--prefix`,
  `--state-dir`, `--port`, `--from`, `--ref`, `--uninstall`, `--purge`). It builds a private Python environment (about
  550 MB, nothing in the system Python or in Open WebUI changes), downloads the OCR models (13 MB, SHA-256 verified),
  writes the unit, starts it, tests it with a built-in picture and **puts everything back when that test fails**
  (a failed update brings the old version back and running). It refuses folders it did not create.
- A failed update of `install.sh` now says what is true afterwards: "the previous version is running again" (and warns when it is not),
  instead of "nothing is left running".
- `python3 -m vrm_structure.selftest` (health, pixel analysis and a text-recognition check on a built-in picture),
  `python3 -m vrm_structure.fetch_models --check`, `tools/vrm_structure/requirements.txt`.
- **Valves**: `vision_service_url` (default `auto`; `off`, or a web address that is always used and whose failures are
  reported), `vision_service_timeout_s` (900), `structure_timeout_s` (60), `structure_max_crops` (3),
  `structure_max_chars` (12000), `structure_crop_prompt`.
- Tests: 213 in total, all passing in the system Python and in a fresh environment with the newest packages (77 in 0.5.2, 19 for the pixel analysis added with it before this release, and: `tests/test_service.py` (14: the service endpoints and the filter together with it),
  `tests/test_install.py` (28: the real `install.sh` runs in a temporary folder with stand-ins for systemctl, uv, setpriv, useradd and
  curl; three of them use the real `setpriv` when run as root), 24 more for the filter's use of the service in `tests/test_filter.py`, 4 for the speed helpers below, 5 for the benchmark helper `tools/bench/ab_eyes.py`, 6 for the full texts and the store key, 2 for the installer without `HOME`, 28 for the status address and the key command, 6 for the installer's status options).

### Changed
- **Speed of the pixel analysis under NumPy 2.5.5.** That release needs about 17 times longer than 2.5.3 for a maximum over the
  colour axis of a picture (`array.max(axis=2)`) and for the mean of selected pixels (107 ms against 6 ms for 3.8 megapixels), which
  made the analysis of one large picture take 22 s instead of 8 s, with identical results. `detect.chan_max` and `detect.mean_color`
  return exactly the same numbers through calls that are fast in every NumPy version; on 28 test pictures the reports are
  identical before and after (same hashes), and the total time went from 398 s to 205 s with the same packages (the largest, a
  5016 x 3276 picture analysed unguarded: 100 s to 43 s; the first run was slowed a little by other work on the machine). Four tests prove
  the equality (including the last bit of the mean, which a plain `cv2.mean` gets wrong) and keep the slow call out of the package.
- The filter asks for the service by itself (`vision_service_url` = `auto`). Without a service nothing changes: one
  `GET /health` per minute at most, an INFO line in the log, no note to the model. A service that answered once is
  trusted for ten minutes at a time; if it fails later, that is reported (`IMAGE STRUCTURE ANALYSIS FAILED (...)`)
  and the block is not stored.
- The pixel analysis of an image starts next to the vision call, so it adds no waiting time.
- **The report no longer loses the long texts of boxes and lines.** The outline of the connections, the process columns, the
  loose boxes and the list of free text lines show only the first 60, 90 and 110 characters of a text (so the structure
  stays readable), and until now that was all the text model got: on a tree diagram with long box texts only 34 % of the
  words of the picture reached it (74 of 219), although the OCR under it had read 98 %. Now every text that was shortened
  is repeated in full in a last section, `FULL TEXT`, with the box id (`[b4]`) or the position of the line, at most 1200
  characters per entry and 4000 characters in all (then one line says how many more were left out). Nothing is added when
  nothing was shortened, and table cells were never shortened. The section comes last, so the filter's `structure_max_chars`
  trim (which cuts the tail) removes it first and the structure stays. A report that reads differently must not be
  answered from analyses stored with the old text: the store key now includes `REPORT_FORMAT` (`vrm_structure/__init__.py`;
  bump it whenever the report text changes), so analyses stored by an earlier build of 0.6.0 are simply not found again.
  Tests: 4 for the report (long box texts, nothing added without need, the two limits, a long free line) and 2 for the key.
- Log lines (counts only, as before): one per structure call, one when a service is found, one per minute when none is.

### Fixed
- **`install.sh` on a machine where `uv` had already fetched a Python for another program** (found by the first install on a
  real machine, 2026-12-17, before this release: Open WebUI's own `uv tool install` had left Python 3.12 in
  `/root/.local/share/uv`). `uv venv` linked that interpreter into the new environment, `/root` is closed to every other
  account, and the unit `vrm-vision` died at once with "Permission denied" (exit status 203/EXEC) until the self-test gave up
  and the installer put the unit back. Now:
  - a Python that uv has to fetch goes into `$PREFIX/python`, and uv looks for managed Pythons only there (it uses the
    system's Python 3.10 or newer when there is one, as before);
  - right after the environment is built, before the 550 MB of packages, the installer checks that an account without
    special rights (the id of `nobody`, through `setpriv`; skipped without root, systemd or `setpriv`) can run its Python,
    and stops with a message that names the interpreter and `--python PATH` when it cannot;
  - an environment left behind by an earlier failed try that fails the same check is built again instead of reused (a good
    one is still reused, so a second try stays quick).
- The closing message of a failed run no longer says only that the files under the program folder stay: it names the account
  and the two folders that stay as well, and the command that removes all of it (`--uninstall --purge`).
- Six tests for this; run against the previous `install.sh`, all six fail.
- **`install.sh` without a `HOME` variable** (found while updating the live service from a transient systemd unit, 2026-12-17: the
  script stopped at once with "HOME: unbound variable", before changing anything, because it runs with `set -u` and looked
  for `uv` in `$HOME/.local/bin`). A missing `HOME` is now no problem for root, and for another account the installer says
  "HOME is not set, so the default folders cannot be chosen: set HOME, or give --prefix, --state-dir and --etc-dir". Two tests
  (the first fails against the previous script).

### Known
- `multi_image_strategy = block` does not use the service.
- The follow-up pipes do not use the service.
- The numbers: 344 of 349 checkable facts (98.6 %) on 32 synthetic pictures nobody tuned on, and 77 of 77 on three real
  diagrams that were used while building it (in-sample). The benchmark gives the same result with the package
  versions of two different days. Real scans and photos will score lower. Not covered yet: leader lines of anatomy
  drawings, rotated pages, handwriting, tables without lines, UI screenshots beyond text lines with positions, white
  text on coloured pills.
- Memory: about 35 MB right after the start, 0.4 to 0.6 GB resident once pictures have been analysed, a peak of 750 MB on
  the heaviest test picture.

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
