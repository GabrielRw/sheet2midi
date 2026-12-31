"""Pixtral / Mistral Vision API adapter for grounded ScoreIR patch repair."""

from __future__ import annotations

import base64
import copy
import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Any, Callable, Union
from urllib import error as urllib_error
from urllib import request as urllib_request

from ..schema import ScoreIR, fraction_to_json
from ..verify.validator import ValidationReport, validate_score
from .omr import apply_vision_patch

DEFAULT_MISTRAL_VISION_MODEL = "pixtral-large-latest"
MISTRAL_CHAT_URL = "https://api.mistral.ai/v1/chat/completions"

SYSTEM_PROMPT = (
    "You are an expert music engraving auditor. Compare the provided sheet music images "
    "against the draft ScoreIR summary and validation issues. Return strictly a single "
    "JSON object matching the patch schema with only the corrections needed. Never invent "
    "notes that are not visible in the images."
)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL | re.IGNORECASE)

TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def encode_image_data_uri(path: Union[str, Path]) -> str:
    """Encode a local image file as a base64 data URI for Mistral Vision requests."""
    img_path = Path(path)
    raw = img_path.read_bytes()
    guessed, _ = mimetypes.guess_type(img_path.name)
    if guessed in ("image/png", "image/jpeg", "image/webp"):
        mime = guessed
    elif img_path.suffix.lower() in (".jpg", ".jpeg"):
        mime = "image/jpeg"
    elif img_path.suffix.lower() == ".webp":
        mime = "image/webp"
    else:
        mime = "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def summarize_score_for_vision(
    score: ScoreIR,
    measure_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Produce a compact JSON ready summary of a ScoreIR for Vision auditing."""
    parts_out: list[dict[str, Any]] = []
    for part in score.parts:
        measures_out: list[dict[str, Any]] = []
        included_nums: set[int] = set()
        for m in part.measures:
            if measure_range is not None and not (measure_range[0] <= m.number <= measure_range[1]):
                continue
            included_nums.add(m.number)
            ev_out: list[dict[str, Any]] = []
            for ev in m.events:
                ed: dict[str, Any] = {
                    "id": ev.id,
                    "voice": ev.voice,
                    "staff": ev.staff,
                    "onset": fraction_to_json(ev.onset),
                    "duration": fraction_to_json(ev.duration),
                    "pitches": [
                        {
                            "midi": p.midi,
                            "step": p.step,
                            "octave": p.octave,
                            **({"alter": p.alter} if p.alter else {}),
                            **({"tie_start": True} if p.tie_start else {}),
                            **({"tie_stop": True} if p.tie_stop else {}),
                        }
                        for p in ev.pitches
                    ],
                }
                if ev.tie_start:
                    ed["tie_start"] = True
                if ev.tie_stop:
                    ed["tie_stop"] = True
                if ev.articulations:
                    ed["articulations"] = list(ev.articulations)
                if ev.ornaments:
                    ed["ornaments"] = list(ev.ornaments)
                if ev.breath_after:
                    ed["breath_after"] = True
                ev_out.append(ed)
            md: dict[str, Any] = {"number": m.number, "events": ev_out}
            if m.time_signature is not None:
                md["time_signature"] = m.time_signature.to_dict()
            if m.key_signature is not None:
                md["key_signature"] = m.key_signature.to_dict()
            if m.repeat_start:
                md["repeat_start"] = True
            if m.repeat_end:
                md["repeat_end"] = True
                md["repeat_times"] = m.repeat_times
            if m.volta is not None:
                md["volta"] = list(m.volta)
            if m.navigation:
                md["navigation"] = list(m.navigation)
            measures_out.append(md)

        p_dict: dict[str, Any] = {
            "id": part.id,
            "name": part.name,
            "instrument": part.instrument,
            "transpose_semitones": part.transpose_semitones,
            "staves": part.staves,
            "measures": measures_out,
            "dynamics": [dm.to_dict() for dm in part.dynamics if dm.measure in included_nums],
            "hairpins": [
                hp.to_dict()
                for hp in part.hairpins
                if hp.start_measure in included_nums or hp.end_measure in included_nums
            ],
            "slurs": [sl.to_dict() for sl in part.slurs],
            "expressions": [ex.to_dict() for ex in part.expressions if ex.measure in included_nums],
        }
        parts_out.append(p_dict)

    return {
        "title": score.title,
        "tempo_marks": [tm.to_dict() for tm in score.tempo_marks],
        "parts": parts_out,
    }


def build_repair_prompt(
    score: ScoreIR,
    report: ValidationReport,
    measure_range: tuple[int, int] | None = None,
) -> str:
    """Build the user prompt asking Mistral Vision to emit a JSON patch object."""
    issues_lines: list[str] = []
    for issue in report.errors[:40]:
        issues_lines.append(f"ERROR [{issue.code}] {issue.location}: {issue.message}")
    for issue in report.warnings[:25]:
        issues_lines.append(f"WARN [{issue.code}] {issue.location}: {issue.message}")
    issues_text = "\n".join(issues_lines) if issues_lines else "None reported."

    summary_json = json.dumps(summarize_score_for_vision(score, measure_range=measure_range), ensure_ascii=False)
    return (
        "Inspect the attached sheet music image(s) and compare every visible measure against "
        "the draft ScoreIR JSON below.\n\n"
        "Check specifically for:\n"
        "1. Wrong clef, key signature, transposition, or shifted pitch register.\n"
        "2. Missing or wrong notes, rests, ties, or tuplet durations causing beat sum errors.\n"
        "3. Missing dynamics (ppp through fff, fp, sfz), hairpins (cresc, dim), and tempo words.\n"
        "4. Missing slurs, articulations, ornaments, breath marks, repeats, voltas, and navigation.\n\n"
        f"Validation issues:\n{issues_text}\n\n"
        f"Draft ScoreIR summary:\n{summary_json}\n\n"
        "Return strictly a valid JSON object matching this patch schema (omit unchanged keys; "
        "return {} if no edits are required):\n"
        "{\n"
        '  "title": "optional string",\n'
        '  "tempo_marks": [{"measure": 1, "onset": 0, "bpm": 108, "text": "Allegretto"}],\n'
        '  "parts": [\n'
        "    {\n"
        '      "id": "P1",\n'
        '      "instrument": "optional profile name",\n'
        '      "transpose_semitones": 0,\n'
        '      "measures": [{"number": 1, "events": [...], "key_signature": {"fifths": 0, "mode": "major"}, "time_signature": {"numerator": 4, "denominator": 4}, "repeat_start": false, "repeat_end": false, "volta": null, "navigation": []}],\n'
        '      "event_updates": [{"id": "event_id", "pitches": [{"midi": 60, "step": "C", "octave": 4}], "articulations": [], "ornaments": [], "duration": 1, "onset": 0, "breath_after": false}],\n'
        '      "slurs": [{"start_event_id": "a", "end_event_id": "b", "voice": "1", "staff": 1}],\n'
        '      "dynamics": [{"measure": 1, "onset": 0, "mark": "mf", "staff": 1}],\n'
        '      "hairpins": [{"start_measure": 1, "start_onset": 0, "end_measure": 2, "end_onset": 0, "kind": "cresc", "staff": 1}],\n'
        '      "expressions": [{"measure": 1, "onset": 0, "text": "dolce", "above": false}]\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )


def parse_json_response(content: str) -> dict[str, Any]:
    """Parse a JSON object returned by Mistral Vision, stripping optional code fences."""
    text = (content or "").strip()
    fence = _FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from Mistral Vision, got {type(parsed).__name__}")
    return parsed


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
        raise RuntimeError(f"Mistral API HTTP {exc.code}: {detail}") from exc


def _merge_patches(patches: list[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    parts_map: dict[str, dict[str, Any]] = {}
    tempo_marks: list[dict[str, Any]] = []

    for patch in patches:
        if "title" in patch:
            merged["title"] = patch["title"]
        if "composer" in patch:
            merged["composer"] = patch["composer"]
        tempo_marks.extend(patch.get("tempo_marks") or [])
        for p_patch in patch.get("parts") or []:
            pid = str(p_patch.get("id", "P1"))
            dest = parts_map.setdefault(pid, {"id": pid})
            for scalar in ("instrument", "transpose_semitones", "midi_program", "staves"):
                if scalar in p_patch:
                    dest[scalar] = p_patch[scalar]
            for list_key in ("measures", "event_updates", "slurs", "dynamics", "hairpins", "expressions"):
                if p_patch.get(list_key):
                    dest.setdefault(list_key, []).extend(p_patch[list_key])

    if tempo_marks:
        merged["tempo_marks"] = tempo_marks
    if parts_map:
        merged["parts"] = list(parts_map.values())
    return merged


def _patch_is_empty(patch: dict[str, Any]) -> bool:
    if not patch:
        return True
    if "title" in patch or "composer" in patch or patch.get("tempo_marks"):
        return False
    for p_patch in patch.get("parts") or []:
        if any(k in p_patch for k in ("instrument", "transpose_semitones", "midi_program", "staves")):
            return False
        if any(p_patch.get(k) for k in ("measures", "event_updates", "slurs", "dynamics", "hairpins", "expressions")):
            return False
    return True


def request_mistral_vision_patch(
    image_paths: list[Path],
    score: ScoreIR,
    *,
    model: str = DEFAULT_MISTRAL_VISION_MODEL,
    api_key: str | None = None,
    base_url: str = MISTRAL_CHAT_URL,
    measure_range: tuple[int, int] | None = None,
    prompt_override: str | None = None,
    temperature: float = 0.0,
    timeout: float = 90.0,
    transport: TransportFn | None = None,
) -> dict[str, Any]:
    """Send sheet music images plus draft ScoreIR summary to Mistral Vision and return a patch dict."""
    if not image_paths:
        raise ValueError("At least one image path is required for Mistral Vision repair.")
    key = api_key or os.environ.get("MISTRAL_API_KEY")
    if not key and transport is None:
        raise RuntimeError(
            "MISTRAL_API_KEY environment variable is not set. "
            "Export MISTRAL_API_KEY or pass --api-key."
        )

    report = validate_score(score)
    prompt = prompt_override if prompt_override is not None else build_repair_prompt(score, report, measure_range=measure_range)
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img_path in image_paths:
        content.append({"type": "image_url", "image_url": encode_image_data_uri(img_path)})

    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    }
    headers = {
        "Authorization": f"Bearer {key or 'mock'}",
        "Content-Type": "application/json",
    }
    send = transport or _default_transport
    response = send(base_url, headers, payload, timeout)
    raw_content = response["choices"][0]["message"]["content"]
    if isinstance(raw_content, list):
        raw_content = "".join(
            block.get("text", "") for block in raw_content if isinstance(block, dict)
        )
    return parse_json_response(str(raw_content))


def repair_score_with_mistral(
    score: ScoreIR,
    image_paths: list[Path],
    *,
    model: str = DEFAULT_MISTRAL_VISION_MODEL,
    api_key: str | None = None,
    base_url: str = MISTRAL_CHAT_URL,
    measure_ranges: list[tuple[int, int]] | None = None,
    audit_warnings: bool = False,
    max_passes: int = 2,
    strips_per_call: int = 4,
    temperature: float = 0.0,
    timeout: float = 90.0,
    transport: TransportFn | None = None,
) -> tuple[ScoreIR, dict[str, Any]]:
    """Iteratively audit and patch a ScoreIR using Pixtral / Mistral Vision."""
    if not image_paths:
        raise ValueError("At least one image path is required for Mistral Vision repair.")

    before_report = validate_score(score)
    chunk_size = max(1, int(strips_per_call))
    all_patches: list[dict[str, Any]] = []
    passes_run = 0
    images_processed = 0
    rolled_back = False

    for _ in range(max(1, int(max_passes))):
        passes_run += 1
        pass_patches: list[dict[str, Any]] = []
        for idx in range(0, len(image_paths), chunk_size):
            batch = image_paths[idx:idx + chunk_size]
            m_range: tuple[int, int] | None = None
            if measure_ranges:
                br = measure_ranges[idx:idx + chunk_size]
                if br:
                    m_range = (br[0][0], br[-1][1])
            images_processed += len(batch)
            patch = request_mistral_vision_patch(
                batch,
                score,
                model=model,
                api_key=api_key,
                base_url=base_url,
                measure_range=m_range,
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

        cur_report = validate_score(score)
        if all(_patch_is_empty(p) for p in pass_patches):
            break
        if cur_report.ok and not (audit_warnings and cur_report.warnings):
            break

    after_report = validate_score(score)
    summary = {
        "model": model,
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
