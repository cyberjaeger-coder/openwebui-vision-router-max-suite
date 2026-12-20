# CLAUDE.md — developer notes for the Vision Router MAX Suite

Open WebUI **filter** that gives any text-only LLM the ability to "see": it sends the image to an Ollama vision
model (side-call), injects the analysis as a system message and removes the raw image from the request.
Two optional **pipes** (follow-ups) ship alongside, and an optional local **Vision Service** (`tools/vrm_structure`,
installed by `install.sh`) adds measured facts about diagrams, tables and drawings. See `README.md` for the
user-facing description.

## Layout

```text
filters/openwebui-vision-router-max-filter.py   the filter (one self-contained file, stdlib + pydantic)
pipes/vision_followup_pipe.py                    experimental follow-up pipe
pipes/graph_followup_pipe.py                     experimental graph/diagram pipe
openwebui_tools/look_at_image_tool.py            the look tool (0.7.0): a thin hand-over; the filter holds the pictures and does the looking
tests/test_filter.py                             offline tests (fake Ollama on 127.0.0.1; a fake Vision Service for the filter side)
tests/test_look.py                               offline tests of the look tool: store, scopes, regions, limits, hint, results, tool file, filter + fakes together
tests/test_adjust.py                             offline tests of tools/vrm_structure/adjust.py (small letters, photograph and page-of-text guard) with fake OCR engines
tests/test_service.py                            offline tests of the service's whole-analysis endpoint and of filter + service together (needs only pydantic)
tests/test_install.py                            offline tests of install.sh: the real script in a temp folder with stand-ins for systemctl, uv, useradd, curl
tests/test_status.py                             offline tests of the read-only status address and of the client-key command (real sockets on 127.0.0.1)
tests/test_structure.py, structure_images.py     offline tests of tools/vrm_structure (pictures drawn with OpenCV; skipped without numpy/OpenCV/scikit-image)
tests/test_bench.py                              offline tests of tools/bench/ab_eyes.py (the scoring helpers and a whole run against fake servers)
tools/vrm_structure/                             the Vision Service and the pixel analysis behind it (see its README):
                                                   service.py (HTTP server, queue), engine.py (loads the filter file as the engine), store.py (SQLite store
                                                   of finished analyses), status_listener.py + clients.py (read-only second address with a key per client),
                                                   selftest.py, fetch_models.py, requirements.txt (tested package set);
                                                   detect.py, tables.py, layers.py, report.py, ocr_engine.py (the analysis),
                                                   adjust.py (second, enlarged reading of small letters; photograph and page-of-text tests),
                                                   synth_photo.py (synthetic photographs of a terminal screen with known text, and their scoreboard)
install.sh                                       one-command installer of the service: private venv, models, systemd unit `vrm-vision`, self-test, rollback
tools/ocr_blocks_prototype.py                    prototype only, not used by the filter: OCR text blocks with pixel coordinates
tools/bench/                                     ab_think.py (thinking on or off) and ab_eyes.py (vision models and an OCR model) on the same pictures through
                                                   the Vision Service; run inside the Open WebUI container; pictures are chosen by file size, never by name, and
                                                   the ground-truth text of real pictures stays on the machine, never in the repository
VERSION / VERSIONING.md / CHANGELOG.md           version policy and history
dist/RELEASE_INFO.txt                            written when a release artifact is built
```

## Commands

```bash
python3 -m unittest discover -s tests -v          # needs only Python 3 and pydantic
VRM_FILTER_PATH=/path/to/other/copy.py python3 -m unittest discover -s tests   # test another copy of the filter
black --check filters tests && python3 -m pyflakes filters tests               # style, if installed
black --check tools/vrm_structure openwebui_tools tests/structure_images.py tests/test_structure.py tests/test_service.py tests/test_install.py tests/test_look.py tests/test_adjust.py   # the structure package, the tool and the new tests are black-formatted too
bash -n install.sh && shellcheck -S style install.sh                            # the installer (shellcheck: `pip install shellcheck-py`)
python3 -m unittest tests.test_service tests.test_install                       # service and installer only (no numpy/OpenCV needed)
PYTHONPATH=tools python3 -m vrm_structure.report picture.png                   # layered analysis of one picture (needs the optional packages and `python3 -m vrm_structure.fetch_models`)
```

The filter must stay importable **without** Open WebUI (that is what makes the tests possible): do not import
from `open_webui`.

## Design rules (do not break these)

1. **A text-only model must never receive a raw image.** If anything goes wrong, `_emergency_strip` removes the
   images and tells the model. Bypass rules (`skip_model_ids`, `native_vision_id_patterns`, `skip_pipe_models`,
   the vision model itself) are the only reasons to leave a request untouched.
2. **Never swallow errors, never cache them.** A failed analysis is reported to the main model
   (`VISION ANALYSIS FAILED … do not guess`) and is not stored.
3. **Log counts only** (one INFO line per request, one more when an image is shrunk, and since 0.6.0 one per Vision Service call,
   one when a service is found and one per minute while none is). Never log message text, image data or file names.
4. **Do not rename or remove existing valves**: users have saved values for them. Add new valves with safe defaults.
5. **Keep the marker contract** (`VISION_META`, `VISION_NEEDS_FOLLOWUP`, `VERIFIER_MISSING`) and the section
   headers `SUMMARY / DETAILS / OCR / UNCERTAINTY`; the pipes and the parser depend on them.
6. Network access goes through `urllib` in worker threads (`asyncio.to_thread`); do not block the event loop.
7. Every behaviour change needs a test in `tests/test_filter.py` (service side: `tests/test_service.py`; installer: `tests/test_install.py`).
8. **The Vision Service is optional and never required.** With `vision_service_url = auto` and no service the filter behaves exactly as
   without the feature: INFO line in the log, no note to the model, at most one `GET /health` per minute. A service that has answered once
   and fails later is reported to the model (`IMAGE STRUCTURE ANALYSIS FAILED (…)`) and that block is not stored (rule 2).
9. **One copy of the analysis logic.** The service's whole-image analysis loads the filter file itself as its engine (`engine.py`); do not
   re-implement prompts, quality gate, retries or thinking handling in the service.
10. **Secrets stay in Open WebUI.** Valves whose names contain `key`, `token`, `secret` or `password` are never sent to the service, and the
   service ignores them if they arrive anyway. Keep both sides in step when adding valves.
11. **The status address is read-only and keyed.** `status_listener.py` serves `GET /health` and `GET /status` and nothing else (no analysis, no change, no
   other method, no page), only with `Authorization: Bearer <key>`, one key per client, only the SHA-256 kept (`clients.py`). It is off unless
   `VRM_STATUS_HOST` is set; never add a route there that does work or shows image data, text or questions, never log a key, and keep the refusal
   counters (`status_refused`) and the 429 limit. The analysis address stays on loopback.
12. **Pictures for the look tool live in memory only, per user and chat.** The store (`sys.modules["_vision_router_max_bridge"]`) is never
   written to disk and never logged; the key is `<user id>|<chat id>` and **both** ids are required (no ids, nothing stored, `LOOK FAILED` on
   look); one chat can never reach another's pictures; the TTL (`look_store_ttl_s`) and the memory cap (`look_store_max_mb`, least recently used
   first) are enforced on every access; the number of looks per answer is limited (`look_max_calls`, keyed by the assistant message id). A look
   returns text only, marks text read from the picture as data, and a failure is `LOOK FAILED: ... do not guess`, never an empty answer, never cached
   (rules 2 and 3 apply). The tool file contains no logic beyond the hand-over.

## Facts about Open WebUI the filter relies on (observed in 0.14.0; re-check after upgrades)

- The **whole chat is rebuilt from the database and resent on every turn**, so an image from an earlier message
  is present in the request of a later, text-only message. The filter therefore inspects all user messages.
- Image URLs are converted to base64 data URIs **before** inlet filters run, so file downloads (and the
  `openwebui_api_key` valve) are normally not needed.
- Function modules are cached by their source text; saving new code in the editor takes effect on the next
  request without restarting Open WebUI. The analysis store additionally lives in `sys.modules`, so it survives
  re-imports (older versions execute the code again on each request).
- Filters selected for a request are the Global ones plus the ones attached to the model, de-duplicated.
- Inlet filters run before the `features` handling (image generation etc.). Image editing in saved chats reads
  the image from the stored chat, not from the message list the filter edits; in temporary chats this was not
  verified.
- Status events (`__event_emitter__`) travel through the websocket; without it the status lines are not shown.
- `__metadata__` carries the user id and the chat id (and `message_id`) to filters **and** to tools (verified live 2026-12-17); the look tool relies on
  it. A tool created through the API with `access_control: {}` is private to its owner (in builds with `access_grants`: `access_grants: []`).
  `POST /api/v1/functions/id/<id>/update` takes `{id, name, meta, content}` and leaves valves, `is_active` and `is_global` alone; `POST /api/v1/tools/create`
  creates a tool. Open WebUI rewrites the plain strings `from utils`, `from apps`, `from main`, `from config` inside plugin code: keep them out of new files.
- Tools are switched on per chat in the "+" menu of the message box (or attached to the model); in the observed build the switch and the per-chat
  "Function calling" parameter are **not** kept across a page reload. A tool call shows up in the stored chat as `output` items of type `function_call`
  and `function_call_output` of the assistant message (read it with `GET /api/v1/chats/<id>`).

## Facts about vision backends (observed with MiniCPM-V 4.6 behind llama.cpp, 2026-12-16)

- The model **thinks** before it answers (llama.cpp returns it as `reasoning_content`). The thinking counts against
  `num_predict`. On a dense diagram it used the whole old default of 650 tokens, so `content` was **empty** and
  the stop reason was `length`. With thinking on, a complete answer needed about 3000 tokens (about 60 s on CPU);
  with `think: false` about 1000 tokens (about 20 s).
- The llama.cpp OpenAI endpoint switches thinking off per request with `chat_template_kwargs: {"enable_thinking": false}`.
  An Ollama-style shim has to translate `think: false` into that; one that only forwards `content` and ignores `think`
  makes thinking impossible to switch off and hides the reasoning.
- Real Ollama answers HTTP 400 (`does not support thinking`) for models that cannot think when `think` is sent, so the
  filter never sends it by default (`vision_thinking = auto`) and remembers a 400.
- An empty answer is a failure, not a result (design rule 2): never inject it, never store it.
- A gateway in front of the vision model can refuse large bodies: an aiohttp server with its default `client_max_size` answers
  HTTP 413 (`Maximum request body size 1048576 exceeded`; the "actual body size" it reports is only what it had read when it
  gave up) above 1 MiB, which is about 780 KB of picture after base64. Since 0.5.2 the filter re-encodes images above
  `max_image_bytes` (700 KB) with Pillow before the call. Raising the limit belongs to the gateway, not to this filter.

## Facts about photographs of screens and pages (observed 2026-12-17 with one real phone photo; re-check with `synth_photo` after changes)

- The pixel analysis was built for clean diagrams. On a photo of a console (1280x720, letters about 9 px high, about 490 words) the
  first version of the report held 2 words, five invented "figures" and about ten block arrows (noise and glyph edges), and the lines
  inside a false figure were dropped. Since the fix: a photograph or a page of text skips connections, block arrows, vertical lines and
  figures (`adjust.is_photo`, `adjust.is_text_page`), a figure with more than 6 OCR lines is dropped as text (`report.MAX_FIGURE_LINES`),
  and small letters are read a second time from an enlarged copy (`adjust.improve`).
- The PP-OCRv5 reading of such a photo **swings with the enlargement factor and the detector size** in a way that is not monotonic: 1.25x
  (detector side 1600) 65 %, 1.5x with side 1920 21 to 27 % (the detector missed half of the lines; the same copy with side 1600 gave 62 %),
  1.75x 63 %, 2x 63 to 68 %, 2.5x 69 to 71 %, 3x 70 %. Memory grows with it (about 765 MB at 2x, 1.6 GB at 3x in the sandbox process:
  `VRM_ADJUST_MAX_MP` caps the copy). Hence two factors and "keep the better reading".
- No gain from: rotating by +-0.4 degrees (the lines tilt by +0.9 to -0.5 degrees from top to bottom, which is perspective), CLAHE,
  level stretching, inverting, `unclip` 1.0/1.3/1.6. Cropping to the text region alone changes the result (54.7 % against 46.5 % at 1x).
- The number of **letters in lines read with confidence 0.6 or more** (`adjust.readable`) tracks the true share of words found well
  (46.5 % to 1579 letters, 26.7 % to 1325, 67.7 % to 3040, 70.8 % to 3170), so it decides between readings without the answer key.
- The median OCR box height is the trigger. On blurred synthetic photos the boxes of several small lines merge into tall ones (24 px
  for 10 px letters), so photographs and pages of text use the wider limit (28 px). An autocorrelation of the ink rows for the line
  pitch was tried instead and rejected: it found no period on the real photo.
- The share of pixels that differ from the 5x5 median alone does not tell a photograph from a text page (dense small text raises it
  to 0.34 to 0.52 as well); it takes the number of colours too (`photo_stats`: real photo 0.323 and 134 colours, clean diagrams
  0.0 to 0.163 and 11 to 203).

## Deploying a new version to an Open WebUI instance

1. Admin → Functions → ⋯ next to the filter → **Edit**.
2. Replace the whole code with the file from `filters/`, check the `version:` header, **Save**.
3. Do **not** overwrite the valve values (they are stored separately from the code).
4. Verify: send an image to a text-only model, then ask a follow-up without an image; the log must show
   `vision-router: … current=1 …` and then `… history=1 …`. Also send one picture above 1 MB: the log shows
   `vision-router: shrank an image …` and the analysis succeeds.
5. Rollback: paste the previous file back and save. Keep a copy of the old code before editing.
6. API route (used 2026-12-18 for the re-ask rule, so that the 150 kB file need not be typed anywhere): first copy the old code to a file
   (read-only `select content from function where id='dynamic_vision_router_max'` on the Open WebUI database). Then, in a browser tab signed in to
   Open WebUI as admin, `fetch` the new file from `raw.githubusercontent.com/<repo>/<full commit id>/filters/openwebui-vision-router-max-filter.py` (CORS allows it),
   take `name` and `meta` from `GET /api/v1/functions/id/dynamic_vision_router_max` and `POST /api/v1/functions/id/dynamic_vision_router_max/update` with
   `{id, name, content, meta}`. Afterwards check that `is_active`, `is_global` and the saved valves (`/valves`) are unchanged and that the stored content
   equals the fetched text. A request that sends `"thanks"` after a picture must log `reask_skip=trivial`. Open WebUI's temporary chat ids (`local:...`) do not
   work for test calls ("Temporary chat expired or unavailable"): test with a plain `/api/chat/completions` call (no chat id, so the look store stays off).

### Deploying the Vision Service (0.6.0 and later; optional)

1. On the machine (or container) that runs Open WebUI: `sudo ./install.sh --dry-run`, read it, then `sudo ./install.sh` from a checkout
   (or `--ref <tag or branch>` to download). It needs about 1.2 GB free disk (the private environment is about 550 MB, the models 13 MB), about 1 GB
   RAM headroom, PyPI and GitHub access; it changes nothing outside `/opt/vrm-vision`, `/var/lib/vrm-vision`, `/etc/vrm-vision`, the unit
   `/etc/systemd/system/vrm-vision.service` and the account `vrm-vision`. Its own self-test must pass or it puts everything back.
   The service account owns nothing, so the Python of the environment must be runnable by any account: `uv venv` alone links a
   Python that uv fetched earlier into `/root/.local/share/uv` (Open WebUI's own install leaves one there), `/root` is mode 700, and the unit
   dies with `Permission denied`, status 203/EXEC (seen on CT 101, 2026-12-17, the first real install; the stand-in tests could not see it
   because they run as one user). Since then the installer sets `UV_PYTHON_INSTALL_DIR=$PREFIX/python`, checks the interpreter as the id
   65534 through `setpriv` right after building the environment, and rebuilds a stale environment that fails the check.
2. `curl http://127.0.0.1:8791/health` answers `"ok": true`; then deploy the filter file (steps above, valves untouched). `vision_service_url` stays `auto`.
3. Verify: send an image to a text-only model; the log shows the `vision-router:` line and a service line; the answer reflects table cells/arrows
   correctly (first live run, 2026-12-17: 4 of 4 answers right on a table with merged headings, 10.5 s through the service). Send the same image again:
   the filter answers from its **own in-process cache** (log `cache_hits=1`), the service is not asked and `/status` shows no store hit. The service's store
   answers only when that cache misses: after an Open WebUI restart (the cache is memory only), with another client, or after the cache entry expired or was
   evicted. So to see `/status` count a hit, restart Open WebUI and ask again.
4. Rollback: `sudo ./install.sh --uninstall` (stored analyses stay unless `--purge`); with `auto` the filter then works alone by itself. The filter file
   can be rolled back independently (a 0.5.x filter simply never looks for the service).
5. Privacy: the store holds the text of finished analyses (not the pictures) for 30 days in `/var/lib/vrm-vision` (mode 0600). `VRM_CACHE=off` in
   `/etc/vrm-vision/vrm-vision.env` keeps them in memory only. The service never writes message text or image data to its log.

6. Update an installed service (done 2026-12-17 for the `FULL TEXT` report): run the installer again with `--ref <full commit id>` (get `install.sh`
   from `raw.githubusercontent.com/<repo>/<commit id>/install.sh`, compare its checksum, then `--dry-run` first). It reuses the environment and
   the models, stops the unit for a few seconds, swaps `app` for the new copy (the old one waits as `app.prev` while the self-test runs and is
   **deleted by `finish()` once it has passed**, so copy the old `app` folder away first if you want a way back), runs the self-test and puts the
   old version back when that fails; the whole run took about 10 s (again on 2026-12-17 at 19:08 for the small-letters fix, 0.7.0: a dry run of
   22 lines, the real run from a transient unit, the unit active again after a few seconds, unit file and env file byte-identical afterwards).
   A repeated picture is answered from the store in about 1 ms afterwards;
   stored analyses made with another `REPORT_FORMAT` are simply not found. The installer needs no `HOME` since the fix of the same day, so it
   also runs from a transient unit (`systemd-run --collect --unit=… -p StandardOutput=file:/tmp/x.log …`), which survives a lost console.

### Deploying the look tool (0.7.0 and later; optional)

1. Update the filter first (steps above: Admin → Functions → Edit, valves untouched). It keeps the pictures and does the looking.
2. Workspace → Tools → **+**, paste `openwebui_tools/look_at_image_tool.py`, save with the id `look_at_image`. Switch it on in the chat ("+" menu → Tools),
   or attach it to the text model (Workspace → Models → Tools) to make it permanent. Through the API: `POST /api/v1/tools/create` with
   `{id, name, content, meta: {description}, access_control: {}}` (private to the creator).
3. Verify with a picture that has small text: ask for it, the model should call `look_at_image` with a region; the result starts `LOOK RESULT (IMAGE 1, cut-out …`.
   A chat without a picture must answer `LOOK FAILED: no picture of this chat is available`. First live run 2026-12-17: a serial plate misread in the whole-picture
   pass was read right by the cut-out look; a later text-only question about the legend was answered from a second look. Second live run 2026-12-17,
   19:13 to 19:17 (Vision Service 0.7.0, the tool file that asks for English questions, Qwen4 Plain, one phone photo of a console screen with 799 known
   tokens; counts only): the first answer made 2 looks on its own (top regions, questions in English, about 2.5 s each) and held 675 of the 799 tokens
   (84.5 %; the pixel report alone 64.6 %); a follow-up about the four bottom lines made 1 look and held 25 of the 29 tokens of those lines. A follow-up
   with other words re-asks the vision model (`reasked=1`, 11.7 s here); only the same picture with the same question is answered from the cache.
4. Rollback: delete the tool (the filter then only holds pictures in memory for nothing: set `look_enabled` off to stop that), or put the previous filter back.
5. Privacy: pictures stay in RAM of the Open WebUI process only, per user and chat, 30 minutes, 64 MB in all; nothing on disk, nothing in the log.
   Known live weakness: the text model writes the question in the conversation language and the vision model answers such questions vaguely; the tool spec
   now asks for English questions, and the measured facts of the cut-out carry the answer when the vision model does not.

## Release checklist (see `VERSIONING.md`)

1. Bump `VERSION` and the `version:` header in the filter, **both pipes and the look tool** (`openwebui_tools/look_at_image_tool.py`).
2. Add a `CHANGELOG.md` entry (Added / Changed / Fixed).
3. Update `README.md` when valves or behaviour change.
4. `python3 -m unittest discover -s tests` must pass.
5. Commit, tag `vX.Y.Z`, create the GitHub release; `dist/RELEASE_INFO.txt` describes the built artifact.

## Improvement backlog (ideas, not promises)

- **Faster vision for follow-ups:** a GPU-hosted VLM (seconds instead of tens of seconds on CPU), or a
  fallback chain (GPU model first, CPU model if it is busy).
- **A `look_at_image(question, image, region)` tool** for tool-capable models: built in 0.7.0 (`openwebui_tools/look_at_image_tool.py`; the filter keeps the
  pictures in memory per user and chat and does the looking; region = pixel box or words; measured facts of the cut-out from the Vision Service) and
  live-tested 2026-12-17 (see "Deploying the look tool"). Still open: a `look_at_image` that finds the text line a marker arrow points at (needs the marker
  detection below), per-question model choice (GPU eye for a look when it is idle), pictures from earlier turns that left the 30-minute window (a persistent
  per-chat store would need a privacy decision: today nothing leaves RAM).
- **Position-aware prompts:** ask the VLM to state where things are (top/bottom/left/right, order of text
  lines). In tests the text model hedged because the description did not say which of two text lines was on top.
- **Persistent analysis store:** built into the Vision Service in 0.6.0 (SQLite, 30 days, 3000 entries, mode 0600; key = engine version, report format
  (`REPORT_FORMAT` in `tools/vrm_structure/__init__.py`: **bump it whenever the text of the pixel report changes**, or stored analyses keep the old text), image hash,
  question, valves). Still open: per-user keys if the instance is multi-tenant (the store is shared between users).
- **Layered detection next to the VLM (built; wired in since 0.6.0 as the Vision Service):** the VLM reads meaning well but is unreliable about positions, merged cells and arrows, so
  exact facts come from pixel analysis and the VLM is used for meaning. Package `tools/vrm_structure` (README there has the measured numbers and caveats):
  OCR lines with positions (PP-OCRv5 through RapidOCR, CPU), boxes and arrow-anchored edges, tables with spans, process columns, per-word colours, labelled
  block arrows with their solid/dashed lines, picture crops. Results of 2026-12-16: 344 of 349 facts (98.6 %) on 32 synthetic pictures nobody tuned on,
  77 of 77 on three real diagrams (in-sample). Real scans and photos will score lower.
  - How it got here (all by hand through the live router, Qwen4 Plain): plain Tesseract text fixed wording but not layout (table: 1 of 3 cells under the right
    condition); text blocks with coordinates helped (tree about 18 of 22 blocks placed right, table 2 of 3) but could not see merged cells, headings in
    coloured pills, or arrows. The pixel analysis supplies those: grid with spans, boxes and edges, arrows with colour, letter, direction and line style.
  - Live check with the report pasted next to the table image: all 5 arrow figures beside rows 3 to 5 were answered correctly and the text model preferred the
    report over MiniCPM's whole-image reading (which had mixed up which drawing belongs to which row). MiniCPM on one cropped drawing alone: arrow colours
    right, R direction wrong, K direction contradictory between its two passes, one invented object. So: detection for directions, line styles and positions;
    the VLM on crops for what a drawing depicts.
  - When OCR text is injected, tell the text model to keep OCR words unless they are clearly garbled (it once "corrected" the valid Polish word `luki` to `łuku`).
  - The report shows long box texts and free lines shortened (60/90/110 characters) so the structure stays readable, and repeats every shortened text in full
    in its last section `FULL TEXT` (≤1200 per entry, ≤4000 in all). Found 2026-12-17 by counting ground-truth words: without it only 34 % of the words of
    a tree diagram reached the text model while the OCR under it read 98 %. Keep that section last: the filter's `structure_max_chars` trim cuts the tail.
  - Still missing: leader lines of anatomy drawings, rotated pages, handwriting, boxless tables, UI screenshots (text lines with positions only), text on
    coloured shapes (the mobile detector misses white-on-dark pills; the 84 MB server detector helps a little).
  - How it is wired in (0.6.0, done): filter valve `vision_service_url` (default `auto`: probe `http://127.0.0.1:8791/health`, 2 s, a miss is remembered for 60 s;
    `off`; or an explicit address whose failures are reported). A protocol-1 service gives the pixel report and crops (the filter does the vision calls and the
    two run side by side); a protocol-2 service with the `analyze` feature takes the whole image (`POST /v1/analyze`, JSON lines: status, then the finished
    block) and runs this very filter file as its engine. The report goes under its own header (the `SUMMARY / DETAILS / OCR / UNCERTAINTY` headers stay
    untouched); each crop (`structure_max_crops`) goes to the vision model with a "what does this drawing depict" prompt that states the directions as given
    facts; a failure of a service that answered once is named in the injected note and never cached. Code: `_service_plan`, `_delegate_analysis`,
    `_call_structure_service`, `_structure_finish` in the filter; `tools/vrm_structure/service.py` on the other side.
  - Compared on 2026-12-17 with `tools/bench/ab_eyes.py` (five pictures from real use, four of them with a known text of 350 words in all; the figure is the share of those
    words found in the model's own text, counts only): MiniCPM-V 4.6 on the CPU with thinking off 25 to 39 % in two runs (8 to 20 s per picture); Qwen3-VL-8B on the GPU 69 %
    (about 14 s per picture, the model swap not counted); PaddleOCR-VL-1.6 through llama-server, prompt `OCR:` 76 % and `Table Recognition:` 85 % (about 1 s per picture).
    For reference the pixel report read 201 of the 350 words before the `FULL TEXT` section and 342 after it. Nothing was changed: MiniCPM-V on the CPU stays the default
    eye, Qwen3-VL-8B is the option when the GPU is idle, PaddleOCR-VL with the table prompt is a cheap second opinion for tables (not wired in). A small sample on one
    machine: a direction, not a benchmark.
- **Photographs, next steps (not built):** (1) a hand-drawn marker arrow on a photo (the live photo had a red one pointing at the last
  line): detect the red stroke and its tip and name the nearest text line ("RED MARKER ... points left at the line: ..."); the
  synthetic scoreboard already measures whether that line is found. (2) Merge the readings of several scales per line: the union of the
  words of all scales reached 82 to 92 % on the real photo, a best-per-position merge only 75 to 79 % (alpha letters x confidence with
  overlap suppression), a containment-based merge 47 % (merged-line boxes win), so a merge needs a per-line quality score first.
  (3) Perspective correction of the text block (keystone) before the second reading. (4) A compact line format when a photo report
  exceeds `structure_max_chars` (a dense console gave 9.4 kB of 12 kB).
- **Table and diagram prompts:** detect the image type first, then ask for a markdown table or a node/edge list.
- **A vision service across hosts** (for example as a node of an external orchestrator) that picks the model (GPU first, CPU as fallback), owns the queue and cache for
  several clients, and returns structured text, with the filter a thin client of the same protocol. The local case is built (0.6.0: queue of one, store, status page).
- **Downscale for speed:** since 0.5.2 only images above `max_image_bytes` are shrunk (to fit a request limit). The pixel analysis scales to 2400 px on the long
  side inside the service (measured: the same facts at 1672, 2000 and 2400 px, two of twelve arrow facts lost at 3000 px). For the whole-image vision pass a cap near
  the model's own pixel budget would cost nothing (MiniCPM-V 4.6 config: `max_slice_nums` 9 × `scale_resolution` 448 gives about 1.8 MP; this is arithmetic from the
  config, not measured, and the model discards what is above), but the biggest lever measured so far is thinking (about 3000 tokens / 60 s with it, about
  1000 tokens / 20 s without). Add counts-only size and latency logging first, then decide from facts.
- **ONNX Runtime memory:** after the first picture the service stays at 0.4 to 0.65 GB resident (the CPU memory arena keeps its buffers). Switching the arena off
  (`enable_cpu_mem_arena = False`) would probably lower that at a small speed cost: measure before changing.
- **Open WebUI front end (not investigated):** during live tests on 2026-12-16 the chat kept showing "Generowanie…" after the backend had finished; a page reload showed the answer.
- **PDF pages as images** (rasterise, then analyse).
- **Adaptive timeouts** from measured latency of the vision backend.
- **Skip re-ask for trivial messages** ("thanks"): built 2026-12-18 as `reask_skip_trivial` (a short English/Polish/Finnish word list, never with a
  question mark or a digit; `_is_trivial_message`). In the same change `reask_with_look_tool` (default off) skips the automatic re-ask when the look tool is
  available to the model (`_look_attached` and a chat scope), because the model then looks again itself; the log line ends with `reask_skip=none|look|trivial`.
  Why the re-ask exists and what it costs: the first description may not mention what a later question asks (about 12 s on the CPU eye, whatever the question);
  the look tool answers only when the model needs it (about 2.5 s, one cut-out). Live on 2026-12-18 (72 h of counts): 33 requests with a picture, 14 follow-ups,
  8 re-asks, the tool attached to no model.
- **CI:** a GitHub Actions workflow that runs the tests on every push and pull request.
- **Pipes:** re-validate or retire them. They read images from the message list they receive and rely on
  markers that the filter injects per request and that are not stored in the chat history.
