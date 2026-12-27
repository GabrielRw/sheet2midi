"""Ingesters for MusicXML, TrompetBox catalogs, PDF rendering, and OMR."""

from .musicxml import load_musicxml
from .omr import (
    AudiverisBackend,
    HomrBackend,
    OMRBackend,
    apply_vision_patch,
    detect_available_backends,
    run_omr,
)
from .pdf_render import crop_system_strips, render_pdf_pages
from .trompetbox import import_arban_dsl, import_charlier_js, import_clarke_json

__all__ = [
    "load_musicxml",
    "import_clarke_json",
    "import_charlier_js",
    "import_arban_dsl",
    "render_pdf_pages",
    "crop_system_strips",
    "OMRBackend",
    "HomrBackend",
    "AudiverisBackend",
    "detect_available_backends",
    "run_omr",
    "apply_vision_patch",
]
