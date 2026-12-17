# CLAUDE.md — developer notes for the Vision Router MAX Suite

Open WebUI **filter** that gives any text-only LLM the ability to "see": it sends the image to an Ollama vision
model (side-call), injects the analysis as a system message and removes the raw image from the request.
Two optional **pipes** (follow-ups) ship alongside. See `README.md` for the user-facing description.

## Layout

```text
filters/openwebui-vision-router-max-filter.py   the filter (one self-contained file, stdlib + pydantic)
pipes/vision_followup_pipe.py                    experimental follow-up pipe
pipes/graph_followup_pipe.py                     experimental graph/diagram pipe
tests/test_filter.py                             offline tests (fake Ollama on 127.0.0.1)
tests/test_structure.py, structure_images.py     offline tests of tools/vrm_structure (pictures drawn with OpenCV; skipped without numpy/OpenCV/scikit-image)
tools/vrm_structure/                             layered pixel analysis of diagrams, tables, drawings (see its README); NOT used by the filter yet
tools/ocr_blocks_prototype.py                    prototype only, not used by the filter: OCR text blocks with pixel coordinates
VERSION / VERSIONING.md / CHANGELOG.md           version policy and history
dist/RELEASE_INFO.txt                            written when a release artifact is built
```

## Commands

```bash
python3 -m unittest discover -s tests -v          # needs only Python 3 and pydantic
VRM_FILTER_PATH=/path/to/other/copy.py python3 -m unittest discover -s tests   # test another copy of the filter
black --check filters tests && python3 -m pyflakes filters tests               # style, if installed
black --check tools/vrm_structure tests/structure_images.py tests/test_structure.py   # the structure package is black-formatted too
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
3. **Log counts only** (one INFO line per request, one more when an image is shrunk). Never log message text, image data or file names.
4. **Do not rename or remove existing valves**: users have saved values for them. Add new valves with safe defaults.
5. **Keep the marker contract** (`VISION_META`, `VISION_NEEDS_FOLLOWUP`, `VERIFIER_MISSING`) and the section
   headers `SUMMARY / DETAILS / OCR / UNCERTAINTY`; the pipes and the parser depend on them.
6. Network access goes through `urllib` in worker threads (`asyncio.to_thread`); do not block the event loop.
7. Every behaviour change needs a test in `tests/test_filter.py`.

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

## Deploying a new version to an Open WebUI instance

1. Admin → Functions → ⋯ next to the filter → **Edit**.
2. Replace the whole code with the file from `filters/`, check the `version:` header, **Save**.
3. Do **not** overwrite the valve values (they are stored separately from the code).
4. Verify: send an image to a text-only model, then ask a follow-up without an image; the log must show
   `vision-router: … current=1 …` and then `… history=1 …`. Also send one picture above 1 MB: the log shows
   `vision-router: shrank an image …` and the analysis succeeds.
5. Rollback: paste the previous file back and save. Keep a copy of the old code before editing.

## Release checklist (see `VERSIONING.md`)

1. Bump `VERSION` and the `version:` header in the filter **and both pipes**.
2. Add a `CHANGELOG.md` entry (Added / Changed / Fixed).
3. Update `README.md` when valves or behaviour change.
4. `python3 -m unittest discover -s tests` must pass.
5. Commit, tag `vX.Y.Z`, create the GitHub release; `dist/RELEASE_INFO.txt` describes the built artifact.

## Improvement backlog (ideas, not promises)

- **Faster vision for follow-ups:** a GPU-hosted VLM (seconds instead of tens of seconds on CPU), or a
  fallback chain (GPU model first, CPU model if it is busy).
- **A `look_at_image(question, image_number)` tool** for tool-capable models, so the text model asks targeted
  questions only when it needs to (instead of the filter deciding when to look again). Needs image access from
  the tool, e.g. a store keyed by image hash. With OCR blocks and coordinates in front of it, Qwen4 Plain asked exactly such
  targeted questions ("is there a coloured box at x 492-656 above 'powinno być sztywne'?"); a region argument (crop by
  coordinates) would let it get the answer.
- **Position-aware prompts:** ask the VLM to state where things are (top/bottom/left/right, order of text
  lines). In tests the text model hedged because the description did not say which of two text lines was on top.
- **Persistent analysis store** (SQLite or a file) so a restart does not forget analyses; per-user keys if the
  instance is multi-tenant (today the store is shared and keyed by image hash).
- **Layered detection next to the VLM (built, not wired in):** the VLM reads meaning well but is unreliable about positions, merged cells and arrows, so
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
  - Still missing: leader lines of anatomy drawings, rotated pages, handwriting, boxless tables, UI screenshots (text lines with positions only), text on
    coloured shapes (the mobile detector misses white-on-dark pills; the 84 MB server detector helps a little).
  - Wiring plan: a small HTTP sidecar (`POST /analyze`, image in, report text + crops out) and a filter valve `structure_service_url` (empty = off, safe default).
    The filter appends the report under its own header (the `SUMMARY / DETAILS / OCR / UNCERTAINTY` headers stay untouched), sends each crop (a limit of a
    few per image) to the vision model with a "what does this drawing depict" prompt that states the directions as given facts, and treats a sidecar failure
    like any other failed analysis (named in the injected note, never cached).
  - Candidates to compare later: PaddleOCR-VL-1.6 (0.9 B, GGUF for llama.cpp) and Qwen3-VL 8B on the GPU as the "eyes" for crops.
- **Table and diagram prompts:** detect the image type first, then ask for a markdown table or a node/edge list.
- **A vision service** (for example as a node of an external orchestrator) that picks the model, owns the queue and cache, and returns structured text, with the filter reduced to a thin client.
- **Downscale for speed:** since 0.5.2 only images above `max_image_bytes` are shrunk (to fit a request limit); a smaller
  side length would also speed up CPU inference.
- **PDF pages as images** (rasterise, then analyse).
- **Adaptive timeouts** from measured latency of the vision backend.
- **Skip re-ask for trivial messages** ("thanks"), by heuristic or by letting the main model request it.
- **CI:** a GitHub Actions workflow that runs the tests on every push and pull request.
- **Pipes:** re-validate or retire them. They read images from the message list they receive and rely on
  markers that the filter injects per request and that are not stored in the chat history.
