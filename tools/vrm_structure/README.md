# vrm_structure: exact facts from diagrams, tables and drawings (pixel analysis, no language model)

A vision language model (VLM) such as MiniCPM-V reads *what a picture means* well, but on diagrams and tables it is
unreliable about *where things are and how they connect*: which arrow points where, which cell is merged, which
drawing sits beside which table row. This package finds those facts with classical image analysis plus OCR and
writes them down as text, so that the VLM (and the text model behind the Vision Router) can use them instead of
guessing. It is a **layered** design, each layer doing what it is good at:

| Layer | What it finds | How |
|---|---|---|
| 1. Text with positions | every text line and word with its box and colour | PP-OCRv5 (Latin, Polish included) through RapidOCR + ONNX Runtime, CPU |
| 2. Structure | boxes and their text, arrow-anchored connections (a tree), tables with merged cells, process columns | colour/outline segmentation, skeleton line ends + arrowhead blobs, grid reconstruction |
| 3. Objects | labelled block arrows (letter, colour, direction), solid/dashed vertical lines and which arrow touches which, picture regions cut out as crops | flat-colour components, silhouette width profile, glyph OCR, ink density |
| 4. Meaning | what a drawing shows, the whole image | the VLM, outside this package: the whole image as today, plus each crop from layer 3 |

`report.render(info)` turns layers 1 to 3 into the text block that is meant to be injected next to the VLM's answer.
Since 0.6.0 the Open WebUI filter uses it through the **Vision Service** below, which `install.sh` (repository root)
installs with one command; the rest of this page is for using the package directly and for development.

## Install and use

```bash
pip install -r tools/vrm_structure/requirements.txt             # the package set that was tested (see the header of that file)
PYTHONPATH=tools python3 -m vrm_structure.fetch_models          # about 13 MB, SHA-256 verified; --check only verifies; --server adds an 84 MB detector
PYTHONPATH=tools python3 -m vrm_structure.report picture.png    # prints the report, writes crops to /tmp/crops
```

```python
from vrm_structure import report
info = report.analyze_full("picture.png", crops_dir="crops")   # all layers
print(report.render(info))                                      # the text for the text model
```

Models are looked up in `tools/vrm_structure/models` or in `$VRM_OCR_MODELS`. CPU only; 1 to 5 seconds per
picture on two cores. Nothing leaves the machine.

The OCR engine is only needed when you do not pass the OCR lines in yourself (`analyze_full(path, lines=...)`),
which is what the tests do.

## The Vision Service (`service.py`, installed by `install.sh`)

```bash
PYTHONPATH=tools python3 -m vrm_structure.service               # 127.0.0.1:8791; install.sh runs it as the systemd unit `vrm-vision`
PYTHONPATH=tools python3 -m vrm_structure.selftest --spawn      # starts one on a free port, tests it with a built-in picture, stops it
```

A standard-library HTTP server in one process. It does the pixel analysis, cuts out the drawings, and, for the whole-image
analysis, runs the **filter file itself** as its engine (`engine.py` loads it by path; the installer copies it next to the
package), so prompts, quality gate, retries and the "never store an error" rules exist once. The vision backend comes
from the valves the filter sends with each request; valves whose names contain `key`, `token`, `secret` or `password` are
never sent and, if sent anyway, never used.

| Endpoint | What it does |
|---|---|
| `GET /health` | `{"ok", "service": "vrm-vision", "protocol": 2, "version", "features": ["structure", "analyze"]}`; `analyze` is listed only when the engine loads |
| `GET /status`, `GET /` | counters, queue, recent analysis times, size and hit counts of the store: as JSON and as a small page |
| `POST /analyze` | pixel analysis only: `{"image_b64", "crops": N}` returns `{"report", "figures": [{"id", "bbox", "facts", "png_b64"}], "n_figures", "size"}` (protocol 1, for filters older than 0.6.0; since 0.7.0 the filter's look tool also uses it with `"crops": 0` to get the measured facts of one cut-out) |
| `POST /v1/analyze` | the whole analysis: `{"image_b64", "question", "valves": {…}}` returns JSON lines, `{"status": …}` while it works, then `{"block", "cached", "ms"}` or `{"error"}` |

* **Store.** Finished analyses go to a SQLite file (mode 0600, 30 days, 3000 entries, key = engine version + report format
  (`REPORT_FORMAT` in `__init__.py`, bumped whenever the report text changes) + image hash + question + valves), so a restart of Open WebUI or of the service forgets nothing. Only complete analyses are stored: an
  error or a partly failed analysis is reported and never stored.
* **Queue.** One whole-image analysis at a time (`VRM_MAX_CONCURRENT`); the others wait and say so in their status line.
* **Guards.** Bodies above 32 MiB and pictures above 24 MiB are refused; pictures above 100 megapixels are refused before
  they are decoded; pictures are scaled down (area interpolation) to 2400 px on the long side before the pixel analysis and the
  report says so. On a table picture the same facts came out at 1672, 2000 and 2400 px; two of twelve arrow facts were lost at 3000 px.
  While it listens on loopback it answers only requests whose Host header is a loopback name; there is no login.
* **A second, read-only address for monitors on other machines** (`status_listener.py`, `clients.py`; off unless `VRM_STATUS_HOST` is set).
  The service itself answers on loopback only and has no login. A monitor elsewhere (the SAMPO cockpit, say) still has to see whether it is
  alive and what it is doing, so one more listener (default port 8792) serves `GET /health` and `GET /status` (the same JSON as on
  loopback: counts, queue, timings, store size; never image data or text) and nothing else: no analysis, no change, no other path, no
  other method (405). Every request needs `Authorization: Bearer <key>`, one key per client:

  ```bash
  PYTHONPATH=/opt/vrm-vision/app /opt/vrm-vision/venv/bin/python -m vrm_structure.clients add cockpit   # prints the key once
  python3 -m vrm_structure.clients list | remove NAME | add NAME --sha256 HEX    # HEX = SHA-256 of a key made elsewhere
  ```

  Only the SHA-256 of a key is kept (`VRM_STATUS_CLIENTS`, default `/etc/vrm-vision/status-clients`, one `name sha256` per line); the
  service reads the file again when it changes, so a client can be added or removed without a restart (the listener itself needs
  `VRM_STATUS_HOST` in the settings file and a restart once; `install.sh --status-host ADDR [--status-port N]` writes it). A client
  address that is refused 30 times in a minute is answered 429 for the rest of it; refusals are counted in `/status` (`status_refused`,
  and `status_requests` for what was served) and noted in the log at most once a minute, with the count only. Keys are never logged.
  The traffic is plain HTTP: use it on a network you trust (a key only allows reading counters). If the address is not there yet when the
  service starts, it tries again every 30 s and the rest of the service is not held up.
* **Settings** (environment, `/etc/vrm-vision/vrm-vision.env` under systemd): `VRM_HOST`, `VRM_PORT`, `VRM_STATUS_HOST`, `VRM_STATUS_PORT`,
  `VRM_STATUS_CLIENTS`, `VRM_MAX_CONCURRENT`, `VRM_CACHE=off`, `VRM_CACHE_TTL_DAYS`, `VRM_CACHE_ENTRIES`, `VRM_STATE_DIR`, `VRM_OCR_MODELS`, `VRM_ENGINE_PATH`, `VRM_ADJUST=off` (no second reading of small letters),
  `VRM_ADJUST_MAX_MP` (largest enlarged copy in megapixels, 3.2; memory is about 250 MB per megapixel), `VRM_ADJUST_MAX_SECONDS` (45).
* **Logs** hold counts and timings only (never image data, text or questions).

## What the report looks like (a table with drawings beside it)

```text
TABLE: 5 rows x 2 columns at x26-1044 y21-938
  row 3, col 1 rowspan=3: 2. Usytuowana jest odpowiednio do powierzchni retencyjnej:
  row 3, col 2: - na przeciwległejścianie [green]tego samego zęba,[/]
FIGURE f1 at x1065-1375 y277-447 - it sits to the right of table row 3 (a drawing or picture; cut out as a separate crop for the vision model):
  - block arrow labelled "K", light green, points right; its tip touches a solid vertical line at x=1159
  - block arrow labelled "R", light yellow, points left; its tip touches a dashed vertical line at x=1303
```

The outline, the columns, the loose boxes and the free text lines show a text only up to 60, 90 and 110 characters
(`TREE_CLIP`, `BOX_CLIP`, `LINE_CLIP` in `report.py`) so that the structure stays easy to read. Every text that was
shortened is repeated in full in a last section, so the text model never has less than the OCR read:

```text
CONNECTIONS (arrows run parent -> child; indentation = depth):
- [b1] "Root node"
  - [b2] "stabilizes the denture during horizontal movements and keep…"
FULL TEXT (the OCR text of the boxes and lines whose text is shortened above; [bN] is the box with that id; keep these words unless they are clearly garbled):
  [b2] "stabilizes the denture during horizontal movements and keeps contact with the tooth ALPHA"
```

At most 1200 characters per entry and 4000 in all (`FULL_TEXT_ENTRY_MAX`, `FULL_TEXT_MAX_CHARS`); beyond that one line says
how many shortened texts are not repeated. Nothing is added when nothing was shortened. The section comes last because the
filter's `structure_max_chars` trim cuts the tail. On a tree diagram with long box texts the words that reached the text
model went from 34 % (74 of 219) to the share the OCR reads.

## How well does it work (measured 2026-12-16; read the caveats)

| Set | Facts checked | Result |
|---|---|---|
| Three real Polish dental diagrams (a tree, a table with drawings, a three-column process chart) | boxes, edges, cells and spans, word colours, arrow facts, column order | 77 of 77. **In-sample**: the detectors were developed on these pictures. |
| 32 synthetic pictures nobody tuned on (`synth.py`: 8 each of trees, tables, process columns, arrow figures) | the same kinds of facts | 344 of 349 = **98.6 %** (trees 98.1, tables 96.8, columns 100, arrows 100) |
| OCR word recall on five real pictures (PP-OCRv5 mobile detector) | words found | 98.2 %, 95.1 %, 99.5 %, 94.7 %, 100 % |

Caveats, so that the numbers are not over-read:

* The synthetic pictures are clean renders in a style the generator author chose. Real scans, photos and JPEGs
  will score lower, and the three real pictures above are in-sample.
* "98 %" is the share of *checkable structural facts* on these sets. It is not "98 % of everything a human reads".
  Pictures without boxes, tables or arrows (a photo, an X-ray, an anatomy drawing) get text lines with positions
  and, for drawings, a crop, and everything else still has to come from the VLM.
* The misses seen so far: OCR dropping the second line of a box, a table whose merged rows leave no visible row
  border, and text on coloured shapes (white on a dark pill) that the mobile detector skips.

A live check on the Open WebUI box (Qwen4 Plain behind the router, 2026-12-16): with the report pasted next to the
image, all five arrow figures beside a table were reported correctly (letter, colour, direction, solid or dashed,
and which coloured word of the row matches), and the model preferred the report over MiniCPM's whole-image reading,
which had mixed up which drawing belongs to which row. MiniCPM looking at one cropped drawing alone named the arrow
colours correctly (green, yellow) and the dashed line, but said the R arrow points right (it points left), gave the K
arrow's direction as left in one of its two passes (it points right) and listed an object that is not there; the text
model flagged the conflict instead of resolving it. That is why detection supplies directions and line styles, and the
VLM is asked what a drawing depicts.

## Small letters and photographs (`adjust.py`)

A photo of a screen or a page gives letters of 8 to 12 px, which the OCR detector reads badly (it finds boxes of text, not of
letters), and noise, moire and the edges of letters look like thin connectors, block arrows and drawings to the shape search.
Two things handle that:

1. **A second reading, enlarged.** After the first OCR pass `adjust.improve` looks at the boxes: at least 8 lines read with
   confidence, and a median box height under 17 px (under 28 px in a photograph or on a page of text, where blurred text makes tall
   merged boxes). The region that holds the text (all lines plus two line heights) is cut out, enlarged with bicubic
   interpolation by 30 / median height (1.25 to 3, steps of 0.25, at most `VRM_ADJUST_MAX_MP` megapixels) and read again with
   a detector size that holds it. The second reading replaces the first only when the lines read with confidence (conf 0.6 or
   more) hold at least 1.1 times the letters; when the first factor gains less than 1.3 times, a second factor (0.625 of the first)
   is tried. Positions are mapped back to the original pixels. Pictures with normal letters never get here.
2. **No shapes in a photograph or a page of text.** `is_photo` (noise: 30 % or more of the pixels differ from their 5x5 median by
   two grey levels, and 100 or more colours of 24-level bins with 50 px each, on a copy of at most 1280 px) and `is_text_page` (30 or
   more lines, at most two boxes) turn the connection search, block arrows, vertical lines and figure regions off; the report says
   so in a `NOTE:` line. A picture region with more than six OCR lines is text, not a figure (`report.MAX_FIGURE_LINES`).

Measured 2026-12-17 (counts only; the real picture's transcription is not in the repository):

| Picture | Words reaching the report | Before |
|---|---|---|
| One real phone photo of a console, 1280x720, letters about 9 px high, about 490 words | 64.6 % (76.5 % with one wrong letter tolerated), no invented figures or arrows | 0.4 % (2 words), five invented figures, about ten arrows |
| `synth_photo` mild, 4 pictures | 99.2 %, arrow line found 4 of 4 | same |
| `synth_photo` medium, 4 pictures | 84.1 %, 4 of 4 | same |
| `synth_photo` hard, 4 pictures | 62.3 %, 3 of 4 | 58.4 % |
| `synth_photo` extreme, 4 pictures (stress: unreadable by design) | 9.2 %, 0 of 4 | same |
| The 32 clean synthetic diagrams | 344 of 349 facts | the same |

Caveats: the second reading costs about 20 to 25 s and 0.4 to 0.5 GB more memory at 3 megapixels on two CPU cores. The result
depends on the factor in a way nobody explains well (the same 1920x1080 copy read 62 % with one detector size and 21 to 27 % with
another), so the code tries a second factor and keeps the better reading, and a different photo can still read worse than a first
reading of 46 %. Not tried or not built: correcting perspective (keystone), taking the best reading per line over several scales
(the union of the words of all scales reaches 82 to 92 % of the known words, a simple merge only 75 to 79 %), and reading
handwriting. Straightening the tilt, CLAHE, level stretching and inverting gave nothing on the real photo.

`python3 -m vrm_structure.synth_photo DIR [N]` writes N synthetic photographs per level with their answer keys and
`python3 -m vrm_structure.synth_photo --score DIR` prints the share of known words found in the report and whether the line under
the red arrow was found (needs Pillow and the DejaVu Sans Mono font; `VRM_FONT_MONO` sets another font file).

## Not done yet (known limits)

* Leader lines and callouts of anatomy drawings (which label points at which part).
* Rotated pages, handwriting, curved or dashed connectors between boxes, tables without borders.
* Photographs with strong perspective or blur: the second reading helps but cannot undo them (see "Small letters and photographs").
  Hand-drawn marks on a photo (a marker arrow) are not detected, only the text around them.
* Screenshots of dialogs: no boxes are reported (boxes of a user interface are nested containers); the text lines with
  positions are listed instead.
* The filter does not use the service in `multi_image_strategy = block`, and the follow-up pipes do not use it.

## Files

| File | Role |
|---|---|
| `ocr_engine.py`, `fetch_models.py` | OCR engine set-up (lazy import) and the model download (SHA-256 verified, `--check`) |
| `detect.py` | boxes, text assignment, arrow-anchored edges |
| `tables.py` | grid reconstruction with row and column spans |
| `layers.py` | colour names, per-word colours, process columns, block arrows, vertical lines, figure facts |
| `report.py` | `analyze_full` (all layers) and `render` (the text); command line entry |
| `service.py`, `engine.py`, `store.py` | the Vision Service: HTTP server and queue, loader of the filter file as engine, SQLite store of finished analyses |
| `status_listener.py`, `clients.py` | the read-only second address with a key per client, and the command that makes and removes the keys |
| `selftest.py` | health, pixel analysis and a text-recognition check on a built-in picture (`--url …` or `--spawn`); what `install.sh` runs last |
| `requirements.txt` | the tested package set: the lower bounds are guesses, only the versions listed in the header comment were verified |
| `adjust.py` | small letters and photographs: the second, enlarged reading of the text region, and the photograph and page-of-text tests |
| `synth.py`, `synth_bench.py` | synthetic pictures with ground truth and their scoreboard (needs Pillow and DejaVu fonts) |
| `synth_photo.py` | synthetic photographs of a terminal screen (tilt, perspective, blur, noise, moire, JPEG) with known text and their scoreboard |

Tests: `python3 -m unittest discover -s tests` (`tests/test_structure.py` and `tests/test_adjust.py` draw their own pictures with
OpenCV and are skipped when numpy, OpenCV or scikit-image are missing; `tests/test_service.py` needs only pydantic).
