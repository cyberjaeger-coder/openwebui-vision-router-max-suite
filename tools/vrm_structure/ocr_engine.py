"""PP-OCRv5 (Latin, includes Polish) through RapidOCR + ONNX Runtime, CPU only. Models: `python3 fetch_models.py`."""

import os

MODELS = (
    os.environ.get(
        "VRM_OCR_MODELS",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
    )
    + os.sep
)


def engine(
    det="pp-ocrv5_mobile_det.onnx", side=1600, box_thresh=0.5, unclip=1.6, thresh=0.3
):
    # imported here so that the rest of the package (and its tests) work without rapidocr installed
    from rapidocr import LangRec, OCRVersion, RapidOCR

    params = {
        "Global.use_cls": False,
        "Global.log_level": "error",
        "Global.max_side_len": 4000,
        "Global.min_side_len": 30,
        "Det.model_path": MODELS + det,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.mean": [0.485, 0.456, 0.406],
        "Det.std": [0.229, 0.224, 0.225],
        "Det.limit_type": "max",
        "Det.limit_side_len": side,
        "Det.thresh": thresh,
        "Det.box_thresh": box_thresh,
        "Det.unclip_ratio": unclip,
        "Rec.model_path": MODELS + "latin_pp-ocrv5_mobile_rec.onnx",
        "Rec.rec_keys_path": MODELS + "ppocrv5_latin_dict.txt",
        "Rec.lang_type": LangRec.LATIN,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
    }
    return RapidOCR(params=params)
