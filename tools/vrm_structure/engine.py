"""The analysis engine of the Vision Service is the Vision Router filter file itself.

One source of truth: the prompts, the quality gate, the retries, the verifier, the handling of thinking models and the
rules about what is never stored all live in `filters/openwebui-vision-router-max-filter.py`. The service imports that
file (it needs only the standard library and pydantic, never Open WebUI) and runs the same function the filter runs
when it works alone. The installer puts a copy next to the package (`engine/`); in a checkout the file is found in
`filters/`. `VRM_ENGINE_PATH` overrides both.
"""

import importlib.util
import os
import sys
import threading
from typing import Any, Callable, Dict, Optional

FILE_NAME = "openwebui-vision-router-max-filter.py"
_LOCK = threading.Lock()
_MODULE: Any = None


class EngineUnavailable(RuntimeError):
    pass


def find_path() -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))  # .../vrm_structure
    parent = os.path.dirname(here)  # installed: <app>   checkout: <repo>/tools
    candidates = [
        os.environ.get("VRM_ENGINE_PATH") or "",
        os.path.join(parent, "engine", FILE_NAME),
        os.path.join(parent, "..", "filters", FILE_NAME),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


def load(local_structure: Callable[[bytes, int], Dict[str, Any]]) -> Any:
    """Imports the filter file once and gives it the pixel-analysis function. Raises EngineUnavailable."""
    global _MODULE
    with _LOCK:
        if _MODULE is not None:
            return _MODULE
        path = find_path()
        if not path:
            raise EngineUnavailable(f"the engine file {FILE_NAME} was not found")
        try:
            spec = importlib.util.spec_from_file_location("vrm_engine", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["vrm_engine"] = mod
            spec.loader.exec_module(mod)
        except Exception as e:  # for example pydantic missing
            sys.modules.pop("vrm_engine", None)
            raise EngineUnavailable(
                f"the engine file could not be loaded ({type(e).__name__})"
            )
        mod._LOCAL_STRUCTURE = (
            local_structure  # from now on the engine asks this process, not a URL
        )
        _MODULE = mod
        return mod


def version(path: Optional[str] = None) -> str:
    """The version line of the engine file ('?' when it cannot be read)."""
    path = path or find_path()
    if not path:
        return "?"
    try:
        with open(path, encoding="utf-8") as fh:
            for _, line in zip(range(40), fh):
                if line.startswith("version:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "?"


def reset_for_tests() -> None:
    global _MODULE
    with _LOCK:
        _MODULE = None
        sys.modules.pop("vrm_engine", None)
