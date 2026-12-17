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

## Install and use

```bash
pip install numpy opencv-python-headless scikit-image rapidocr onnxruntime
PYTHONPATH=tools python3 -m vrm_structure.fetch_models          # about 13 MB; --server adds a 84 MB detector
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

## What the report looks like (a table with drawings beside it)

```text
TABLE: 5 rows x 2 columns at x26-1044 y21-938
  row 3, col 1 rowspan=3: 2. Usytuowana jest odpowiednio do powierzchni retencyjnej:
  row 3, col 2: - na przeciwległejścianie [green]tego samego zęba,[/]
FIGURE f1 at x1065-1375 y277-447 - it sits to the right of table row 3 (a drawing or picture; cut out as a separate crop for the vision model):
  - block arrow labelled "K", light green, points right; its tip touches a solid vertical line at x=1159
  - block arrow labelled "R", light yellow, points left; its tip touches a dashed vertical line at x=1303
```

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

## Not done yet (known limits)

* Leader lines and callouts of anatomy drawings (which label points at which part).
* Rotated pages, handwriting, curved or dashed connectors between boxes, tables without borders.
* Screenshots of dialogs: no boxes are reported (boxes of a user interface are nested containers); the text lines with
  positions are listed instead.
* Wiring into the filter (a service the filter calls, crops analysed by the VLM) is a separate step; see `CLAUDE.md`.

## Files

| File | Role |
|---|---|
| `ocr_engine.py`, `fetch_models.py` | OCR engine set-up (lazy import) and the model download |
| `detect.py` | boxes, text assignment, arrow-anchored edges |
| `tables.py` | grid reconstruction with row and column spans |
| `layers.py` | colour names, per-word colours, process columns, block arrows, vertical lines, figure facts |
| `report.py` | `analyze_full` (all layers) and `render` (the text); command line entry |
| `synth.py`, `synth_bench.py` | synthetic pictures with ground truth and their scoreboard (needs Pillow and DejaVu fonts) |

Tests: `python3 -m unittest discover -s tests` (`tests/test_structure.py` draws its own pictures with OpenCV and is
skipped when numpy, OpenCV or scikit-image are missing).
