"""Ingesters for MusicXML, TrompetBox catalogs, PDF rendering, and OMR."""

from .homr_instrumented import infer_canonical_opening_time_for_staff, resolve_tromr_onnx_paths
from .musicxml import load_musicxml
from .musicxml_sanitize import (
    postprocess_homr_musicxml,
    sanitize_musicxml,
    stitch_musicxml_files,
    stitch_musicxml_strings,
)
from .omr import (
    AudiverisBackend,
    HomrBackend,
    OMRBackend,
    apply_vision_patch,
    detect_available_backends,
    run_omr,
)
from .pdf_render import (
    compute_safe_render_dpi,
    crop_system_strips,
    preprocess_scan_image,
    render_pdf_pages,
)
from .segnet_geometry import (
    SegNetBlob,
    apply_segnet_geometry_oracle,
    extract_staff_notehead_blobs,
    measure_blob_diatonic_step,
)
from .trompetbox import import_arban_dsl, import_charlier_js, import_clarke_json
from .vision_mistral import (
    DEFAULT_MISTRAL_VISION_MODEL,
    build_repair_prompt,
    encode_image_data_uri,
    repair_score_with_mistral,
    request_mistral_vision_patch,
)

__all__ = [
    "load_musicxml",
    "resolve_tromr_onnx_paths",
    "infer_canonical_opening_time_for_staff",
    "sanitize_musicxml",
    "postprocess_homr_musicxml",
    "stitch_musicxml_strings",
    "stitch_musicxml_files",
    "import_clarke_json",
    "import_charlier_js",
    "import_arban_dsl",
    "compute_safe_render_dpi",
    "preprocess_scan_image",
    "render_pdf_pages",
    "crop_system_strips",
    "SegNetBlob",
    "extract_staff_notehead_blobs",
    "measure_blob_diatonic_step",
    "apply_segnet_geometry_oracle",
    "OMRBackend",
    "HomrBackend",
    "AudiverisBackend",
    "detect_available_backends",
    "run_omr",
    "apply_vision_patch",
    "DEFAULT_MISTRAL_VISION_MODEL",
    "encode_image_data_uri",
    "build_repair_prompt",
    "request_mistral_vision_patch",
    "repair_score_with_mistral",
]
