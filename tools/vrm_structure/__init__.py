"""Layered image structure analysis for the Vision Router (pixel analysis, no language model).

Layers: OCR text lines with positions, boxes/arrows/tables/columns, block arrows and lines, picture regions.
Entry points: `report.analyze_full(path)` and `report.render(info)`; CLI: `python3 -m vrm_structure.report image.png`
(with `tools` on PYTHONPATH). Optional dependencies: numpy, opencv-python-headless, scikit-image, rapidocr + onnxruntime.
"""

# Bump when the text of the pixel report changes: the service keeps finished analyses (key = this, the engine
# version, the picture, the question and the settings), and an analysis made with the old report text must not be served.
REPORT_FORMAT = "3"  # 2: the FULL TEXT section (box and line texts shortened in the outline are repeated in full); 3: small-letter and photograph notes
