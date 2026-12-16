"""Downloads the three OCR model files (about 13 MB) from the oar-ocr GitHub release into ./models (or $VRM_OCR_MODELS)."""

import os
import sys
import urllib.request

BASE = "https://github.com/GreatV/oar-ocr/releases/download/v0.3.0/"
FILES = [
    "pp-ocrv5_mobile_det.onnx",
    "latin_pp-ocrv5_mobile_rec.onnx",
    "ppocrv5_latin_dict.txt",
]
OPTIONAL = [
    "pp-ocrv5_server_det.onnx"
]  # 84 MB, more accurate on dense pages, 3-5x slower


def main():
    dest = os.environ.get(
        "VRM_OCR_MODELS",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
    )
    os.makedirs(dest, exist_ok=True)
    for name in FILES + (OPTIONAL if "--server" in sys.argv else []):
        path = os.path.join(dest, name)
        if os.path.exists(path):
            print("have", name)
            continue
        print("downloading", name)
        urllib.request.urlretrieve(BASE + name, path)
    print("models in", dest)


if __name__ == "__main__":
    main()
