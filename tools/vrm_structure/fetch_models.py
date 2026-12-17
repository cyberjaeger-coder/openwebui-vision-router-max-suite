"""Downloads the three OCR model files (about 13 MB) from the oar-ocr GitHub release into ./models (or $VRM_OCR_MODELS).

Every file is checked against the SHA-256 recorded here, so a damaged download or a changed release file is refused
instead of being used. A file that is already there with the right checksum is not downloaded again.

    python3 -m vrm_structure.fetch_models              # the three files the service needs
    python3 -m vrm_structure.fetch_models --server     # plus the 84 MB server detector (more accurate, 3-5x slower)
    python3 -m vrm_structure.fetch_models --check      # only verify what is there (exit 1 when something is missing)
"""

import hashlib
import os
import sys
import urllib.request

BASE = "https://github.com/GreatV/oar-ocr/releases/download/v0.3.0/"
FILES = {
    "pp-ocrv5_mobile_det.onnx": "1eb7b4f7ab657ebd1c66d5f79bca7497f29768a2e3c15e52daecbba1a8e4a039",
    "latin_pp-ocrv5_mobile_rec.onnx": "e3a6bfeea1c8a01d6fccfd480a0bd363fd907f8c65931e228bb2736f5c3e142f",
    "ppocrv5_latin_dict.txt": "ccbcc45730b3fbbd9050c5bc74db6a99067141ef1035e3d14889a84a6b9b1aff",
}
OPTIONAL = {
    # 84 MB, more accurate on dense pages, 3-5x slower; no recorded checksum: checked for size only
    "pp-ocrv5_server_det.onnx": None,
}
OPTIONAL_MIN_BYTES = 80_000_000


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_good(path: str, want: "str | None") -> bool:
    if not os.path.isfile(path):
        return False
    if want is None:
        return os.path.getsize(path) >= OPTIONAL_MIN_BYTES
    return sha256_of(path) == want


def models_dir() -> str:
    return os.environ.get(
        "VRM_OCR_MODELS",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
    )


def download(name: str, dest: str, want: "str | None") -> None:
    part = dest + ".part"
    last = None
    for attempt in (1, 2, 3):
        try:
            with urllib.request.urlopen(BASE + name, timeout=120) as r, open(
                part, "wb"
            ) as out:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            if want is not None and sha256_of(part) != want:
                raise OSError("the checksum of the downloaded file is wrong")
            if want is None and os.path.getsize(part) < OPTIONAL_MIN_BYTES:
                raise OSError("the downloaded file is too small")
            os.replace(part, dest)
            return
        except OSError as e:
            last = e
            print(f"  attempt {attempt} failed ({type(e).__name__}: {e})")
    if os.path.exists(part):
        os.remove(part)
    raise SystemExit(f"could not download {name}: {last}")


def main() -> None:
    dest_dir = models_dir()
    wanted = dict(FILES)
    if "--server" in sys.argv:
        wanted.update(OPTIONAL)
    if "--check" in sys.argv:
        missing = [
            n for n, w in wanted.items() if not is_good(os.path.join(dest_dir, n), w)
        ]
        for n in missing:
            print("missing or damaged:", n)
        if missing:
            raise SystemExit(1)
        print("models are in place:", dest_dir)
        return
    os.makedirs(dest_dir, exist_ok=True)
    for name, want in wanted.items():
        path = os.path.join(dest_dir, name)
        if is_good(path, want):
            print("have", name)
            continue
        print("downloading", name)
        download(name, path, want)
    print("models in", dest_dir)


if __name__ == "__main__":
    main()
