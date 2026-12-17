"""Layered image structure analysis for the Vision Router (pixel analysis, no language model).

Layers: OCR text lines with positions, boxes/arrows/tables/columns, block arrows and lines, picture regions.
Entry points: `report.analyze_full(path)` and `report.render(info)`; CLI: `python3 -m vrm_structure.report image.png`
(with `tools` on PYTHONPATH). Optional dependencies: numpy, opencv-python-headless, scikit-image, rapidocr + onnxruntime.
"""
