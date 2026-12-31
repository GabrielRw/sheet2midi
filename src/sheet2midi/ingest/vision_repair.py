"""Pluggable Vision LLM repair (Gemini + Pixtral) with measure aligned stacked visual diffs."""

from __future__ import annotations

import base64
import copy
import json
import mimetypes
import os
from pathlib import Path
from typing import Any, Callable, Union
from urllib import error as urllib_error
from urllib import request as urllib_request

from ..schema import ScoreIR
from ..verify.validator import ValidationReport, flagged_measures_from_report, validate_score
from .omr import apply_vision_patch
from .vision_mistral import (
    DEFAULT_MISTRAL_VISION_MODEL,
    SYSTEM_PROMPT,
    _merge_patches,
    _patch_is_empty,
    build_repair_prompt,
    parse_json_response,
    request_mistral_vision_patch,
    summarize_score_for_vision,
)

DEFAULT_GEMINI_VISION_MODEL = "gemini-2.5-pro"
GEMINI_GENERATE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def resolve_vision_provider(provider: str = "auto") -> str:
    """Resolve 'auto' to 'gemini' when GEMINI_API_KEY is set, else 'mistral'."""
    norm = (provider or "auto").strip().lower()
    if norm in ("gemini", "mistral"):
        return norm
    if norm == "auto":
        if os.environ.get("GEMINI_API_KEY"):
            return "gemini"
        if os.environ.get("MISTRAL_API_KEY"):
            return "mistral"
        return "gemini"
    raise ValueError(f"Unknown vision provider: {provider!r}. Expected auto, gemini, or mistral.")


def infer_system_measure_ranges(score: ScoreIR, strip_count: int) -> list[tuple[int, int]]:
    """Infer (start_measure, end_measure) range for each cropped system strip."""
    if strip_count <= 0:
        return []
    if not score.parts or not score.parts[0].measures:
        return [(1, 1)] * strip_count
    measures = score.parts[0].measures
    nums = [m.number for m in measures]
    if strip_count == 1:
        return [(nums[0], nums[-1])]

    # Use explicit new_system breaks when they partition cleanly into strip_count groups
    groups: list[list[int]] = []
    cur: list[int] = []
    for idx, m in enumerate(measures):
        if idx > 0 and m.new_system and cur:
            groups.append(cur)
            cur = []
        cur.append(m.number)
    if cur:
        groups.append(cur)
    if len(groups) == strip_count:
        return [(g[0], g[-1]) for g in groups]

    # Otherwise partition measures evenly across strips
    n = len(nums)
    ranges: list[tuple[int, int]] = []
    for i in range(strip_count):
        start_i = (i * n) // strip_count
        end_i = ((i + 1) * n) // strip_count - 1
        start_i = min(start_i, n - 1)
        end_i = max(start_i, min(end_i, n - 1))
        ranges.append((nums[start_i], nums[end_i]))
    return ranges


def build_visual_diff_prompt(
    score: ScoreIR,
    report: ValidationReport,
    measure_range: tuple[int, int],
    *,
    is_stacked_diff: bool = False,
) -> str:
    """Build a measure scoped repair prompt optimized for stacked original vs draft comparison."""
    lo, hi = measure_range
    if not is_stacked_diff:
        return build_repair_prompt(score, report, measure_range=measure_range)

    scoped_issues: list[str] = []
    for issue in report.issues:
        tag = "ERROR" if issue.level == "error" else "WARN"
        if f":m{lo}" in issue.location or any(f":m{m}" in issue.location for m in range(lo, hi + 1)):
            scoped_issues.append(f"{tag} [{issue.code}] {issue.location}: {issue.message}")
    issues_text = "\n".join(scoped_issues) if scoped_issues else "None reported in this range."
    summary_json = json.dumps(summarize_score_for_vision(score, measure_range=measure_range), ensure_ascii=False)

    uncertainty_lines: list[str] = []
    omr_conf = (score.source or {}).get("omr_confidence") if isinstance(score.source, dict) else None
    if isinstance(omr_conf, dict):
        for entry in omr_conf.get("measures") or []:
            if not isinstance(entry, dict):
                continue
            m_num = entry.get("measure")
            if not isinstance(m_num, int) or not (lo <= m_num <= hi):
                continue
            reasons = entry.get("flagged_reasons") or []
            toks = entry.get("uncertain_tokens") or []
            if not reasons and not toks:
                continue
            tok_parts: list[str] = []
            for tok in toks[:4]:
                if not isinstance(tok, dict):
                    continue
                p1 = tok.get("pitch", "?")
                p2 = tok.get("top2_pitch", "?")
                l1 = tok.get("lift", "_")
                l2 = tok.get("top2_lift", "_")
                pm = tok.get("pitch_margin", "?")
                lm = tok.get("lift_margin", "?")
                tok_parts.append(
                    f"tok#{tok.get('token_index', '?')} {p1}({l1}) vs {p2}({l2}) [pitch_m={pm}, lift_m={lm}]"
                )
            detail = "; ".join(tok_parts) if tok_parts else ", ".join(str(r) for r in reasons)
            uncertainty_lines.append(f"- m{m_num} [{', '.join(str(r) for r in reasons)}]: {detail}")
    uncertainty_block = (
        "\nOMR Logit Uncertainty Hints (verify these exact notes/accidentals against the TOP PANEL):\n"
        + "\n".join(uncertainty_lines)
        + "\n"
        if uncertainty_lines
        else ""
    )

    return (
        f"You are comparing measures {lo} through {hi} using a stacked visual diff image.\n"
        "TOP PANEL: Original published sheet music scan.\n"
        "BOTTOM PANEL: Current draft ScoreIR rendered back to notation.\n\n"
        "Audit EVERY visible note, rest, beam, triplet/sextuplet numeral, dot, tie, accidental, "
        "octave register, slur, articulation, dynamic, hairpin, and rehearsal mark.\n"
        "Pay special attention to 16th note triplets misread as plain 16ths, dropped trailing notes "
        "in fast bars, shifted dynamics, missing crescendo/diminuendo hairpins, and single note octave errors.\n"
        "When replacing events or markings in a measure, set \"replace_slurs\": true and "
        "\"replace_dynamics\": true / \"replace_hairpins\": true for that measure so stale OMR markings are removed.\n\n"
        f"Validator flags for mm. {lo}..{hi}:\n{issues_text}\n"
        f"{uncertainty_block}\n"
        f"Draft ScoreIR (mm. {lo}..{hi}):\n{summary_json}\n\n"
        "Return strictly a single JSON patch object (return {} if both panels match identically):\n"
        "{\n"
        '  "parts": [\n'
        "    {\n"
        '      "id": "P1",\n'
        '      "replace_slurs": true,\n'
        '      "replace_dynamics": true,\n'
        '      "replace_hairpins": true,\n'
        '      "measures": [{"number": 1, "events": [...]}],\n'
        '      "event_updates": [{"id": "event_id", "pitches": [...], "duration": "1/6"}],\n'
        '      "slurs": [{"start_event_id": "a", "end_event_id": "b", "voice": "1", "staff": 1}],\n'
        '      "dynamics": [{"measure": 1, "onset": 0, "mark": "p", "staff": 1}],\n'
        '      "hairpins": [{"start_measure": 1, "start_onset": 0, "end_measure": 1, "end_onset": 4, "kind": "cresc", "staff": 1}]\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )


def _encode_inline_image(path: Union[str, Path]) -> dict[str, str]:
    p = Path(path)
    raw = p.read_bytes()
    guessed, _ = mimetypes.guess_type(p.name)
    if guessed in ("image/png", "image/jpeg", "image/webp"):
        mime = guessed
    elif p.suffix.lower() in (".jpg", ".jpeg"):
        mime = "image/jpeg"
    elif p.suffix.lower() == ".webp":
        mime = "image/webp"
    else:
        mime = "image/png"
    return {
        "mime_type": mime,
        "data": base64.b64encode(raw).decode("ascii"),
    }


def _default_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Vision API HTTP {exc.code}: {detail}") from exc


def request_gemini_vision_patch(
    image_paths: list[Path],
    score: ScoreIR,
    *,
    model: str = DEFAULT_GEMINI_VISION_MODEL,
    api_key: str | None = None,
    measure_range: tuple[int, int] | None = None,
    is_stacked_diff: bool = False,
    temperature: float = 0.0,
    timeout: float = 90.0,
    transport: TransportFn | None = None,
) -> dict[str, Any]:
    """Send sheet music or stacked visual diff strips plus draft ScoreIR to Gemini Vision."""
    if not image_paths:
        raise ValueError("At least one image path is required for Gemini Vision repair.")
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key and transport is None:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export GEMINI_API_KEY or pass --api-key."
        )

    report = validate_score(score)
    if measure_range is not None:
        prompt = build_visual_diff_prompt(score, report, measure_range, is_stacked_diff=is_stacked_diff)
    else:
        prompt = build_repair_prompt(score, report, measure_range=None)

    parts: list[dict[str, Any]] = [{"text": prompt}]
    for img_path in image_paths:
        parts.append({"inline_data": _encode_inline_image(img_path)})

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }
    url = f"{GEMINI_GENERATE_URL.format(model=model)}?key={key or 'mock'}"
    headers = {"Content-Type": "application/json"}
    send = transport or _default_transport
    response = send(url, headers, payload, timeout)
    candidates = response.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini Vision response returned no candidates.")
    text_parts = candidates[0].get("content", {}).get("parts", [])
    raw_content = "".join(p.get("text", "") for p in text_parts if isinstance(p, dict))
    return parse_json_response(raw_content)


def repair_score_with_vision(
    score: ScoreIR,
    image_paths: list[Path],
    *,
    provider: str = "auto",
    model: str | None = None,
    api_key: str | None = None,
    measure_ranges: list[tuple[int, int]] | None = None,
    visual_diff_images: list[Path] | None = None,
    audit_warnings: bool = True,
    audit_all_strips: bool = False,
    max_passes: int = 2,
    strips_per_call: int = 1,
    temperature: float = 0.0,
    timeout: float = 90.0,
    transport: TransportFn | None = None,
) -> tuple[ScoreIR, dict[str, Any]]:
    """Iteratively audit and patch a ScoreIR using Gemini or Pixtral Vision on aligned strips."""
    active_images = visual_diff_images if visual_diff_images else image_paths
    if not active_images:
        raise ValueError("At least one image path is required for Vision repair.")

    chosen = resolve_vision_provider(provider)
    chosen_model = model or (DEFAULT_GEMINI_VISION_MODEL if chosen == "gemini" else DEFAULT_MISTRAL_VISION_MODEL)
    is_stacked = bool(visual_diff_images)
    inferred_ranges = measure_ranges if measure_ranges else infer_system_measure_ranges(score, len(active_images))

    before_report = validate_score(score)
    chunk_size = max(1, int(strips_per_call))
    all_patches: list[dict[str, Any]] = []
    passes_run = 0
    images_processed = 0
    rolled_back = False

    for pass_idx in range(max(1, int(max_passes))):
        passes_run += 1
        cur_report = validate_score(score)
        flagged_ms = flagged_measures_from_report(cur_report)
        pass_patches: list[dict[str, Any]] = []

        for idx in range(0, len(active_images), chunk_size):
            batch = active_images[idx:idx + chunk_size]
            batch_ranges = inferred_ranges[idx:idx + chunk_size]
            m_range = (batch_ranges[0][0], batch_ranges[-1][1]) if batch_ranges else None

            # On subsequent passes, skip clean strips with no errors or flagged warnings
            if pass_idx > 0 and m_range is not None:
                range_ms = set(range(m_range[0], m_range[1] + 1))
                if not (range_ms & flagged_ms):
                    continue

            images_processed += len(batch)
            if chosen == "gemini":
                patch = request_gemini_vision_patch(
                    batch,
                    score,
                    model=chosen_model,
                    api_key=api_key,
                    measure_range=m_range,
                    is_stacked_diff=is_stacked,
                    temperature=temperature,
                    timeout=timeout,
                    transport=transport,
                )
            else:
                prompt_override = (
                    build_visual_diff_prompt(score, cur_report, m_range, is_stacked_diff=True)
                    if (is_stacked and m_range is not None)
                    else None
                )
                patch = request_mistral_vision_patch(
                    batch,
                    score,
                    model=chosen_model,
                    api_key=api_key,
                    measure_range=m_range,
                    prompt_override=prompt_override,
                    temperature=temperature,
                    timeout=timeout,
                    transport=transport,
                )
            pass_patches.append(patch)
            all_patches.append(patch)
            if not _patch_is_empty(patch):
                pre_rep = validate_score(score)
                snapshot = copy.deepcopy(score)
                apply_vision_patch(score, patch)
                post_rep = validate_score(score)
                if len(post_rep.errors) > len(pre_rep.errors):
                    score.__dict__.clear()
                    score.__dict__.update(snapshot.__dict__)
                    rolled_back = True

        after_pass_report = validate_score(score)
        after_flagged = flagged_measures_from_report(after_pass_report)
        all_empty = all(_patch_is_empty(p) for p in pass_patches)
        if all_empty:
            break
        if after_pass_report.ok and not (audit_warnings and after_flagged):
            break

    after_report = validate_score(score)
    summary = {
        "provider": chosen,
        "model": chosen_model,
        "stacked_diff": is_stacked,
        "audit_all_strips": audit_all_strips,
        "passes_run": passes_run,
        "images_processed": images_processed,
        "rolled_back": rolled_back,
        "before_errors": len(before_report.errors),
        "before_warnings": len(before_report.warnings),
        "after_errors": len(after_report.errors),
        "after_warnings": len(after_report.warnings),
        "patches": all_patches,
        "merged_patch": _merge_patches(all_patches),
    }
    return score, summary
