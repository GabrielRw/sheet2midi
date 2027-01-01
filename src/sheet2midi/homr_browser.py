"""Async browser runner for the full homr OMR pipeline inside Pyodide WASM.

Reuses homr's pure Python geometry, dewarping, staff grouping, triplet restoration,
and MusicXML generator directly inside Pyodide while delegating ONNX inference to
JavaScript onnxruntime-web via `js_bridge`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
import xml.etree.ElementTree as ET
from typing import Any, Callable


def install_pyodide_shims() -> None:
    """Register minimal stub modules for native packages unavailable in Pyodide."""
    for mod_name in ("onnxruntime", "requests", "pypdfium2", "rapidocr", "lzma"):
        if mod_name in sys.modules:
            continue
        if importlib.util.find_spec(mod_name) is not None:
            continue
        stub = types.ModuleType(mod_name)
        if mod_name == "onnxruntime":
            stub.InferenceSession = object  # type: ignore[attr-defined]
            stub.OrtValue = object  # type: ignore[attr-defined]
            stub.set_default_logger_severity = lambda *_args, **_kwargs: None  # type: ignore[attr-defined]
            stub.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]
        elif mod_name == "requests":
            class _ReqErr(Exception):
                pass
            stub.exceptions = types.SimpleNamespace(RequestException=_ReqErr)  # type: ignore[attr-defined]
        elif mod_name == "rapidocr":
            stub.RapidOCR = object  # type: ignore[attr-defined]
        sys.modules[mod_name] = stub


def _maybe_js_bytes_to_py(raw: Any) -> bytes:
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    if hasattr(raw, "to_bytes"):
        return bytes(raw.to_bytes())
    if hasattr(raw, "to_py"):
        conv = raw.to_py()
        if isinstance(conv, (bytes, bytearray)):
            return bytes(conv)
        return bytes(conv)
    return bytes(raw)


def _maybe_js_to_numpy_uint8(raw: Any) -> Any:
    import numpy as np

    if isinstance(raw, np.ndarray):
        return raw.astype(np.uint8, copy=False)
    if hasattr(raw, "to_py"):
        buf = raw.to_py()
        return np.frombuffer(buf, dtype=np.uint8) if isinstance(buf, (bytes, bytearray, memoryview)) else np.asarray(buf, dtype=np.uint8)
    return np.frombuffer(bytes(raw), dtype=np.uint8)


def _maybe_js_to_numpy_float32(raw: Any) -> Any:
    import numpy as np

    if isinstance(raw, np.ndarray):
        return raw.astype(np.float32, copy=False)
    if hasattr(raw, "to_py"):
        return np.asarray(raw.to_py(), dtype=np.float32)
    return np.asarray(raw, dtype=np.float32)


def _enhance_contrast_bgr(image_bgr: Any) -> Any:
    """Gentle autocontrast + unsharp mask matching sheet2midi.ingest.pdf_render.preprocess_scan_image."""
    import cv2
    import numpy as np
    from PIL import Image, ImageFilter, ImageOps

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    pil_img = Image.fromarray(gray, mode="L")
    pil_img = ImageOps.autocontrast(pil_img, cutoff=2)
    pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=8))
    return cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_GRAY2BGR)


async def _run_segnet_page(
    preprocessed_bgr: Any,
    js_bridge: Any,
    *,
    win_size: int = 320,
    step_size: int = 320,
    batch_size: int = 2,
    on_patch_progress: Callable[[int, int], None] | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    # homr.segmentation.inference_segnet.inference expects grayscale converted back to BGR CHW float32
    import cv2
    import numpy as np
    from homr.segmentation.inference_segnet import extract_patch, merge_patches

    image_bgr = preprocessed_bgr if preprocessed_bgr.ndim == 3 else cv2.cvtColor(preprocessed_bgr, cv2.COLOR_GRAY2BGR)
    image = np.transpose(image_bgr, (2, 0, 1)).astype(np.float32)
    _, h, w = image.shape

    coords: list[tuple[int, int]] = []
    for y_loop in range(0, max(h, win_size), step_size):
        y = min(y_loop, h - win_size)
        for x_loop in range(0, max(w, win_size), step_size):
            x = min(x_loop, w - win_size)
            coords.append((y, x))

    total_patches = max(1, len(coords))
    data: list[Any] = []
    batch: list[Any] = []
    done = 0

    async def _flush() -> None:
        nonlocal done
        if not batch:
            return
        n = len(batch)
        stacked = np.ascontiguousarray(np.stack(batch, axis=0), dtype=np.float32)
        raw_out = await js_bridge.runSegnetBatch(stacked.ravel().tolist(), n)
        arr = _maybe_js_to_numpy_uint8(raw_out).reshape(n, win_size, win_size)
        for i in range(n):
            data.append(arr[i])
        done += n
        batch.clear()
        if on_patch_progress is not None:
            on_patch_progress(done, total_patches)

    for y, x in coords:
        batch.append(extract_patch(image, y, x, win_size))
        if len(batch) >= batch_size:
            await _flush()
    await _flush()

    merged = merge_patches(data, (int(h), int(w)), win_size, step_size)
    stems_rests = (merged == 1).astype(np.uint8)
    notehead = (merged == 2).astype(np.uint8)
    clefs_keys = (merged == 3).astype(np.uint8)
    staff = (merged == 4).astype(np.uint8)
    symbols = (merged == 5).astype(np.uint8)
    return staff, symbols, stems_rests, notehead, clefs_keys


def _softmax(logits: Any) -> Any:
    import numpy as np

    z = np.asarray(logits, dtype=np.float32)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


async def _group_staffs_async(predictions: Any, staffs: list[Any], js_bridge: Any) -> list[Any]:
    import numpy as np
    from homr import staff_relations as sr

    # 1. Join horizontal pieces
    hpairs = sr.horizontal_pairs(staffs)
    if hpairs:
        unit = float(np.median([s.average_unit_size for s in staffs]))
        page, scale = sr.page_channels(predictions, unit)
        hcrops, hfeats = sr.horizontal_inputs(page, scale, staffs, hpairs)
        if len(hcrops) > 0:
            raw_h = await js_bridge.runStaffPieces(
                np.ascontiguousarray(hcrops, dtype=np.float32).ravel().tolist(),
                np.ascontiguousarray(hfeats, dtype=np.float32).ravel().tolist(),
                int(len(hcrops)),
            )
            h_logits = _maybe_js_to_numpy_float32(raw_h).reshape(len(hcrops), 2)
            staffs = sr.join_staff_pieces(staffs, hpairs, _softmax(h_logits))

    # 2. Group vertical pairs into systems / grand staves
    vpairs, vcrops = sr.page_inputs(predictions, staffs)
    if not vpairs:
        return sr.group_staffs(staffs, [], np.zeros((0, len(sr.CLASSES)), dtype=np.float32))

    raw_v = await js_bridge.runStaffRelations(
        np.ascontiguousarray(vcrops, dtype=np.float32).ravel().tolist(),
        int(len(vcrops)),
    )
    v_logits = _maybe_js_to_numpy_float32(raw_v).reshape(len(vcrops), len(sr.CLASSES))
    return sr.group_staffs(staffs, vpairs, _softmax(v_logits))


async def _read_numbers_async(gray: Any, symbols: list[Any], staff: Any, js_bridge: Any) -> list[Any]:
    import cv2
    import numpy as np
    from homr import number_recognition as nr
    from homr.model import BarLine
    from homr.transformer.vocabulary import nonote

    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    lines = nr.staff_lines(staff, gray.shape[0])
    if lines is None:
        return symbols

    async def _run_batch(crops: list[Any]) -> list[Any]:
        if not crops:
            return []
        batch = np.ascontiguousarray(
            np.stack(crops).astype(np.float32)[:, None] / 255.0,
            dtype=np.float32,
        )
        raw = await js_bridge.runNumbers(batch.ravel().tolist(), int(len(crops)))
        payload = json.loads(str(raw))
        numerators = np.asarray(payload["numerator"], dtype=np.float32)
        denominators = np.asarray(payload["denominator"], dtype=np.float32)
        counts = np.asarray(payload["count"], dtype=np.float32)
        readings: list[Any] = []
        for num_l, den_l, cnt_l in zip(numerators, denominators, counts, strict=True):
            numerator, p_num = nr.decode_digits(_softmax(num_l))
            p_den = _softmax(den_l[None])[0]
            denominator = nr.DENOMINATORS[int(p_den.argmax())] or None
            count, p_cnt = nr.decode_digits(_softmax(cnt_l))
            readings.append(
                nr.Reading(numerator, denominator, count, p_num * float(p_den.max()), p_cnt)
            )
        return readings

    time_signatures = [
        (symbol, x)
        for symbol in symbols
        if symbol.rhythm.startswith("timeSignature/")
        for x in [nr._symbol_x(symbol)]
        if x is not None
    ]
    ts_readings = await _run_batch([nr.crop_at(gray, x, lines) for _, x in time_signatures])
    for (symbol, _), reading in zip(time_signatures, ts_readings, strict=True):
        if (
            reading.numerator
            and reading.denominator in nr.READ_DENOMINATORS
            and reading.probability_time_signature >= nr.min_probability
        ):
            symbol.rhythm = f"timeSignature{reading.numerator}/{reading.denominator}"

    if staff.is_grandstaff:
        return symbols

    measures = nr._measures(symbols)
    barlines = [s.center[0] for s in staff.symbols if isinstance(s, BarLine)]
    intervals, matches_measures = nr.measure_intervals(
        gray, lines, barlines, len(measures), nr._starts_with_barline(symbols)
    )
    lengths = [
        nr._measure_length(symbols, m)
        for m in measures
        if sum(nr._is_timed(symbols[i]) for i in m) > 1
    ]
    typical_length = sorted(lengths)[len(lengths) // 2] if lengths else None
    rests = []
    others: dict[int, list[int]] = {}
    for measure_no, measure in enumerate(measures):
        rest_index = nr._full_measure_rest(symbols, measure, typical_length)
        if rest_index is None:
            continue
        rest = symbols[rest_index]
        bounds = nr._measure_bounds(measure_no, nr._symbol_x(rest), intervals, matches_measures)
        if bounds is not None:
            bounds = (nr._content_start(symbols, measure, bounds[0], lines), bounds[1])
        rests.append((measure_no, rest, bounds))
        others[id(rest)] = [
            i for i in measure if i != rest_index and symbols[i].rhythm.startswith(("rest", "chord"))
        ]
    all_bounds = [bounds for _, _, bounds in rests]
    readable = [
        (measure_no, rest, bounds)
        for measure_no, rest, bounds in rests
        if bounds is not None and (matches_measures or all_bounds.count(bounds) == 1)
    ]
    rest_readings = await _run_batch(
        [nr.crop_at(gray, (b[0] + b[1]) / 2.0, lines) for _, _, b in readable]
    )
    numbers = {
        id(rest): reading.count
        for (_, rest, _), reading in zip(readable, rest_readings, strict=True)
        if reading.probability_count >= nr.min_probability
    }
    dropped: set[int] = set()
    for _measure_no, rest, _ in rests:
        number = numbers.get(id(rest))
        if number is None or number < 1:
            if nr._is_multirest(rest.rhythm):
                number = 1
            else:
                continue
        dropped.update(others[id(rest)])
        if number == 1:
            rest.rhythm = "measureRest"
            rest.pitch = rest.lift = rest.articulation = rest.slur = nonote
        else:
            rest.rhythm = f"rest_{number}m"
    return [symbol for i, symbol in enumerate(symbols) if i not in dropped]


async def _parse_staff_async(
    debug: Any,
    index: int,
    staff: Any,
    image: Any,
    regions: Any,
    t_cfg: Any,
    inv_vocabs: dict[str, dict[int, str]],
    page_to_input_image: Any,
    js_bridge: Any,
) -> list[Any]:
    import numpy as np
    from homr.staff_parsing import _get_symbol_center, prepare_staff_image
    from homr.transformer.vocabulary import EncodedSymbol, is_upper_or_has_no_position

    staff_image, transformed_staff, staff_to_page = prepare_staff_image(
        debug, index, staff, image, regions=regions
    )
    h, w = staff_image.shape[:2]
    flat_u8 = np.ascontiguousarray(staff_image, dtype=np.uint8).ravel()
    raw_json = await js_bridge.runTromrStaff(flat_u8.tobytes(), int(h), int(w))
    rows = json.loads(str(raw_json))

    symbols: list[Any] = []
    for r_id, p_id, l_id, a_id, s_id, pos_id, ax, ay in rows:
        r_tok = inv_vocabs["rhythm"].get(int(r_id), "")
        if r_tok in ("[BOS]", "[EOS]", "[PAD]", ""):
            continue
        p_tok = inv_vocabs["pitch"].get(int(p_id), "[PAD]")
        l_tok = inv_vocabs["lift"].get(int(l_id), "[PAD]")
        a_tok = inv_vocabs["articulation"].get(int(a_id), "[PAD]")
        s_tok = inv_vocabs["slur"].get(int(s_id), "[PAD]")
        pos_tok = inv_vocabs["position"].get(int(pos_id), "[PAD]")
        if p_tok in ("[BOS]", "[EOS]", "[PAD]"):
            p_tok = ""
        if l_tok in ("[BOS]", "[EOS]", "[PAD]"):
            l_tok = ""
        if a_tok in ("[BOS]", "[EOS]", "[PAD]"):
            a_tok = ""
        if s_tok in ("[BOS]", "[EOS]", "[PAD]"):
            s_tok = ""
        if pos_tok in ("[BOS]", "[EOS]", "[PAD]"):
            pos_tok = ""
        symbols.append(
            EncodedSymbol(
                rhythm=r_tok,
                pitch=p_tok,
                lift=l_tok,
                articulation=a_tok,
                slur=s_tok,
                position=pos_tok,
                coordinates=np.array([[float(ax), float(ay)]], dtype=np.float32),
            )
        )

    if not staff.is_grandstaff:
        symbols = [s for s in symbols if is_upper_or_has_no_position(s.position)]

    symbols = await _read_numbers_async(staff_image, symbols, transformed_staff, js_bridge)
    from .ingest.homr_postprocess import attach_caesuras_to_symbols

    attach_caesuras_to_symbols(staff_image, symbols, transformed_staff)
    for sym in symbols:
        center = _get_symbol_center(sym)
        if center is not None:
            sym.image_coordinates = page_to_input_image(staff_to_page(center))
    return symbols


async def recognize_pages_homr_browser(
    page_bytes_list: list[Any],
    js_bridge: Any,
    *,
    solo_mode: bool = False,
    preprocess: bool = True,
    progress_cb: Callable[[str, int], None] | None = None,
) -> list[str]:
    """Run the full homr OMR pipeline across one or more encoded page images in Pyodide."""
    install_pyodide_shims()

    import cv2
    import numpy as np
    from homr import color_adjust
    from homr.autocrop import autocrop_with_offset
    from homr.bar_line_detection import add_bar_lines_to_staffs, detect_bar_lines, prepare_bar_line_image
    from homr.bounding_boxes import create_bounding_ellipses, create_rotated_bounding_boxes
    from homr.debug import Debug
    from homr.model import InputPredictions
    from homr.music_xml_generator import XmlGeneratorArguments, generate_xml, last_time_signatures
    from homr.noise_filtering import filter_predictions
    from homr.note_detection import add_notes_to_staffs, combine_noteheads_with_stems
    from homr.point_mapping import chain, undo_crop, undo_resize
    from homr.resize import resize_image
    from homr.staff_detection import (
        break_wide_fragments,
        detect_staff,
        estimate_unit_size_from_clefs,
        make_lines_stronger,
    )
    from homr.staff_parsing import _assign_parts, _clean_up_voice, _leading_signs, _measure_rests_like
    from homr.staff_regions import StaffRegions
    from homr.system_repair import _layout, repair_systems
    from homr.transformer.configs import Config

    t_cfg = Config()
    inv_vocabs = {
        "rhythm": {v: k for k, v in t_cfg.rhythm_vocab.items()},
        "pitch": {v: k for k, v in t_cfg.pitch_vocab.items()},
        "lift": {v: k for k, v in t_cfg.lift_vocab.items()},
        "articulation": {v: k for k, v in t_cfg.articulation_vocab.items()},
        "slur": {v: k for k, v in t_cfg.slur_vocab.items()},
        "position": {v: k for k, v in t_cfg.position_vocab.items()},
    }

    xml_pages: list[str] = []
    inherited_times: list[Any] | None = None
    total_pages = max(1, len(page_bytes_list))
    xml_args = XmlGeneratorArguments()

    for page_idx, raw_page in enumerate(page_bytes_list, start=1):
        img_bytes = _maybe_js_bytes_to_py(raw_page)
        buf = np.frombuffer(img_bytes, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode page image {page_idx}.")

        if preprocess:
            image = _enhance_contrast_bgr(image)

        image, crop_top_left = autocrop_with_offset(image)
        cropped_shape = image.shape
        image = resize_image(image)
        preprocessed = color_adjust.apply_clahe(image)

        def _seg_prog(done: int, tot: int, _pidx: int = page_idx) -> None:
            if progress_cb is not None:
                base = 52 + int(((_pidx - 1) / total_pages) * 42)
                span = int((1.0 / total_pages) * 14)
                pct = base + int((done / max(1, tot)) * span)
                progress_cb(f"Scanning page {_pidx} of {total_pages} (layout {done}/{tot})...", pct)

        staff_m, symbols_m, stems_m, notehead_m, clefs_m = await _run_segnet_page(
            preprocessed, js_bridge, batch_size=2, on_patch_progress=_seg_prog
        )
        orig_resized = cv2.resize(image, (staff_m.shape[1], staff_m.shape[0]))
        prep_resized = cv2.resize(preprocessed, (staff_m.shape[1], staff_m.shape[0]))
        predictions = InputPredictions(
            original=orig_resized,
            preprocessed=prep_resized,
            notehead=notehead_m.astype(np.uint8),
            symbols=symbols_m.astype(np.uint8),
            staff=staff_m.astype(np.uint8),
            clefs_keys=clefs_m.astype(np.uint8),
            stems_rest=stems_m.astype(np.uint8),
        )
        to_input_image = chain(undo_resize(cropped_shape, predictions.preprocessed.shape), undo_crop(*crop_top_left))
        debug = Debug(predictions.original, f"/tmp/page-{page_idx}.png", False)
        predictions = filter_predictions(predictions, debug)
        predictions.staff = make_lines_stronger(predictions.staff, (1, 2))

        noteheads = create_bounding_ellipses(predictions.notehead, min_size=(4, 4))
        staff_fragments = create_rotated_bounding_boxes(
            predictions.staff, skip_merging=True, min_size=(5, 1), max_size=(10000, 100)
        )
        clefs_keys = create_rotated_bounding_boxes(
            predictions.clefs_keys, min_size=(20, 40), max_size=(1000, 1000)
        )
        stems_rest = create_rotated_bounding_boxes(predictions.stems_rest)
        bar_line_img = prepare_bar_line_image(predictions.stems_rest)
        bar_lines = create_rotated_bounding_boxes(bar_line_img, skip_merging=True, min_size=(1, 5))

        staff_fragments = break_wide_fragments(staff_fragments)
        noteheads_with_stems = combine_noteheads_with_stems(noteheads, stems_rest)
        if noteheads_with_stems:
            avg_nh = float(np.median([nh.notehead.size[1] for nh in noteheads_with_stems]))
        else:
            unit_size = estimate_unit_size_from_clefs(staff_fragments, clefs_keys)
            if unit_size is None:
                continue
            avg_nh = unit_size

        all_nh = [nh.notehead for nh in noteheads_with_stems]
        all_stems = [n.stem for n in noteheads_with_stems if n.stem is not None]
        bar_lines_or_rests = [
            line
            for line in bar_lines
            if not line.is_overlapping_with_any(all_nh) and not line.is_overlapping_with_any(all_stems)
        ]
        bar_line_boxes = detect_bar_lines(bar_lines_or_rests, avg_nh)
        staffs = detect_staff(debug, predictions.staff, staff_fragments, clefs_keys, bar_line_boxes, predictions.symbols)
        if not staffs:
            continue
        add_bar_lines_to_staffs(staffs, bar_line_boxes)
        add_notes_to_staffs(staffs, noteheads_with_stems, predictions.symbols, predictions.notehead)

        multi_staffs = await _group_staffs_async(predictions, staffs, js_bridge)
        multi_staffs = repair_systems(debug, multi_staffs)

        parts = [tuple(range(len(row.staffs))) for row in multi_staffs]
        if len({len(s.staffs) for s in multi_staffs}) > 1:
            assigned = _assign_parts(multi_staffs)
            if assigned is None:
                multi_staffs = [single for row in multi_staffs for single in row.break_apart()]
                parts = [(0,)] * len(multi_staffs)
            else:
                parts = assigned

        number_of_voices = max(len(s.staffs) for s in multi_staffs)
        layout = next(_layout(row) for row in multi_staffs if len(row.staffs) == number_of_voices)
        total_staves = sum(len(p) for p in parts)
        regions = StaffRegions(multi_staffs)
        results: dict[tuple[int, int], list[Any]] = {}
        staff_heights: list[float] = []
        parsed_count = 0

        for voice in range(number_of_voices):
            for staff_index, row in enumerate(multi_staffs):
                if voice not in parts[staff_index]:
                    continue
                staff = row.staffs[parts[staff_index].index(voice)]
                parsed_count += 1
                if progress_cb is not None:
                    base = 52 + int((((page_idx - 1) / total_pages) * 42) + ((1.0 / total_pages) * 14))
                    span = int((1.0 / total_pages) * 28)
                    pct = min(94, base + int((parsed_count / max(1, total_staves)) * span))
                    progress_cb(f"Reading staff {parsed_count} of {total_staves}...", pct)

                if solo_mode:
                    sh = max(1.0, float(staff.max_y - staff.min_y))
                    if staff_heights and sh < 0.72 * float(np.median(staff_heights)):
                        continue
                    staff_heights.append(sh)
                    if hasattr(staff, "is_grandstaff") and staff.is_grandstaff:
                        staff.is_grandstaff = False

                syms = await _parse_staff_async(
                    debug,
                    parsed_count - 1,
                    staff,
                    predictions.preprocessed,
                    regions,
                    t_cfg,
                    inv_vocabs,
                    to_input_image,
                    js_bridge,
                )
                if syms:
                    results[(staff_index, voice)] = syms

        voices: list[list[Any]] = []
        for voice in range(number_of_voices):
            result_for_voice: list[Any] = []
            for staff_index, slots in enumerate(parts):
                voice_syms = results.get((staff_index, voice))
                shown = [results[(staff_index, v)] for v in slots if (staff_index, v) in results]
                if voice not in slots and shown:
                    clefs = next(
                        (_leading_signs(results[k], ("clef",)) for k in sorted(results) if k[1] == voice),
                        None,
                    )
                    voice_syms = _measure_rests_like(shown[0], layout[voice], clefs)
                if voice_syms is None:
                    continue
                result_for_voice.extend(voice_syms)
                from homr.transformer.vocabulary import EncodedSymbol

                result_for_voice.append(EncodedSymbol("newline"))
            voices.append(_clean_up_voice(result_for_voice))

        xml_el = generate_xml(xml_args, voices, "", inherited_times)
        inherited_times = last_time_signatures(xml_el)
        from .ingest.homr_postprocess import restore_compound_duplets_xml

        xml_str = restore_compound_duplets_xml(ET.tostring(xml_el, encoding="unicode", xml_declaration=True))
        xml_pages.append(xml_str)

    return xml_pages
