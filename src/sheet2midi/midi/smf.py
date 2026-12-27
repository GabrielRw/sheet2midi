"""Pure stdlib SMF Format 1 binary encoder, decoder, and inspector."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, Union

from ..realize.performance import RealizedPerformance


def encode_vlq(value: int) -> bytes:
    """Encode a non negative integer as a MIDI variable length quantity."""
    v = max(0, int(value))
    out = [v & 0x7F]
    v >>= 7
    while v:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.reverse()
    return bytes(out)


def decode_vlq(data: bytes, offset: int) -> tuple[int, int]:
    """Decode a MIDI variable length quantity starting at offset. Returns (value, new_offset)."""
    value = 0
    pos = offset
    while pos < len(data):
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            return value, pos
    raise ValueError("Truncated VLQ in MIDI stream")


def _meta_event(meta_type: int, payload: bytes) -> bytes:
    return bytes([0xFF, meta_type]) + encode_vlq(len(payload)) + payload


def _build_track_chunk(raw_events: list[tuple[int, int, int, bytes]], end_tick: int | None = None) -> bytes:
    """Sort (tick, priority, seq, payload) events and pack into an MTrk chunk."""
    ordered = sorted(raw_events, key=lambda e: (e[0], e[1], e[2]))
    buf = bytearray()
    last_tick = 0
    for tick, _, _, payload in ordered:
        t = max(last_tick, int(tick))
        buf.extend(encode_vlq(t - last_tick))
        buf.extend(payload)
        last_tick = t
    eot_delta = max(0, int(end_tick) - last_tick) if end_tick is not None else 0
    buf.extend(encode_vlq(eot_delta) + b"\xFF\x2F\x00")
    return struct.pack(">4sI", b"MTrk", len(buf)) + bytes(buf)


def write_midi(performance: RealizedPerformance, out_path: Union[str, Path, None] = None) -> bytes:
    """Encode a RealizedPerformance as Standard MIDI File Format 1 bytes."""
    ppq = max(24, int(performance.ppq))
    tracks_bin: list[bytes] = []

    # Track 0: Conductor track (track name, time signatures, key signatures, tempo map, markers)
    conductor: list[tuple[int, int, int, bytes]] = []
    seq = 0
    title_bytes = performance.title.encode("utf-8", errors="replace")[:120]
    conductor.append((0, 0, seq, _meta_event(0x03, title_bytes)))
    seq += 1

    for tick, num, den in performance.time_sigs:
        if den > 0 and (den & (den - 1)) == 0:
            den_pow = max(0, min(6, int(round(math.log2(den)))))
        else:
            den_pow = 2
        payload = bytes([max(1, min(255, num)), den_pow, 24, 8])
        conductor.append((tick, 1, seq, _meta_event(0x58, payload)))
        seq += 1

    for tick, fifths, mode in performance.key_sigs:
        sf = struct.pack("b", max(-7, min(7, int(fifths))))
        payload = sf + bytes([1 if mode else 0])
        conductor.append((tick, 1, seq, _meta_event(0x59, payload)))
        seq += 1

    for tick, bpm in performance.tempo_events:
        us_per_quarter = max(1, min(0xFFFFFF, round(60_000_000.0 / max(10.0, float(bpm)))))
        conductor.append((tick, 2, seq, _meta_event(0x51, us_per_quarter.to_bytes(3, "big"))))
        seq += 1

    for tick, text in performance.markers:
        m_bytes = text.encode("utf-8", errors="replace")[:120]
        conductor.append((tick, 3, seq, _meta_event(0x06, m_bytes)))
        seq += 1

    tracks_bin.append(_build_track_chunk(conductor, end_tick=performance.total_ticks))

    # Track 1..N: Instrument tracks
    for r_track in performance.tracks:
        ev_list: list[tuple[int, int, int, bytes]] = []
        seq = 0
        ch = max(0, min(15, r_track.channel))
        name_bytes = r_track.name.encode("utf-8", errors="replace")[:120]
        ev_list.append((0, 0, seq, _meta_event(0x03, name_bytes)))
        seq += 1

        # Program change at tick 0
        ev_list.append((0, 1, seq, bytes([0xC0 | ch, max(0, min(127, r_track.program))])))
        seq += 1

        # Control change events (priority 2)
        for cc in r_track.ccs:
            c_num = max(0, min(127, cc.controller))
            c_val = max(0, min(127, cc.value))
            ev_list.append((max(0, cc.tick), 2, seq, bytes([0xB0 | ch, c_num, c_val])))
            seq += 1

        # Lyric meta events (0xFF 0x05, priority 2)
        for lyr in r_track.lyrics:
            l_bytes = lyr.text.encode("utf-8", errors="replace")[:120]
            ev_list.append((max(0, lyr.tick), 2, seq, _meta_event(0x05, l_bytes)))
            seq += 1

        # Flatten notes and prevent unclosed overlapping identical pitches on the same channel
        notes_sorted = sorted(r_track.notes, key=lambda n: (n.tick_on, n.pitch, n.tick_off))
        last_off_for_pitch: dict[int, int] = {}
        active_note_tuples: list[tuple[int, int, int]] = []  # (tick_on, tick_off, pitch, vel)

        # Pair up events cleanly by ensuring no earlier same pitch Note Off lands after a new Note On
        by_pitch: dict[int, list[tuple[int, int, int]]] = {}
        for n in notes_sorted:
            p = max(0, min(127, n.pitch))
            t_on = max(0, n.tick_on)
            t_off = max(t_on + 1, n.tick_off)
            v = max(1, min(127, n.velocity))
            by_pitch.setdefault(p, []).append((t_on, t_off, v))

        for p, spans in by_pitch.items():
            spans.sort(key=lambda s: (s[0], s[1]))
            for i, (t_on, t_off, v) in enumerate(spans):
                if i + 1 < len(spans):
                    next_on = spans[i + 1][0]
                    if t_off > next_on:
                        t_off = max(t_on + 1, next_on)
                        if t_on >= next_on:
                            continue
                ev_list.append((t_on, 3, seq, bytes([0x90 | ch, p, v])))
                seq += 1
                ev_list.append((t_off, 0, seq, bytes([0x80 | ch, p, 0])))
                seq += 1
                active_note_tuples.append((t_on, t_off, p))
                last_off_for_pitch[p] = t_off

        tracks_bin.append(_build_track_chunk(ev_list))

    header = struct.pack(">4sIHHH", b"MThd", 6, 1, len(tracks_bin), ppq)
    data = header + b"".join(tracks_bin)

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return data


def _compute_duration_seconds(total_ticks: int, ppq: int, tempo_changes: list[tuple[int, float]]) -> float:
    if total_ticks <= 0 or ppq <= 0:
        return 0.0
    changes = sorted(tempo_changes, key=lambda x: x[0]) if tempo_changes else [(0, 120.0)]
    if changes[0][0] > 0:
        changes.insert(0, (0, 120.0))
    sec = 0.0
    for i, (tick, bpm) in enumerate(changes):
        if tick >= total_ticks:
            break
        next_tick = changes[i + 1][0] if i + 1 < len(changes) else total_ticks
        seg_end = min(total_ticks, next_tick)
        if seg_end > tick:
            sec += ((seg_end - tick) / ppq) * (60.0 / max(1.0, bpm))
    return sec


def parse_midi(data: bytes) -> dict[str, Any]:
    """Decode Standard MIDI File bytes and return a rich inspection dictionary."""
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("Not a valid MIDI file (missing MThd header)")
    hdr_len, fmt, ntrks, ppq = struct.unpack(">IHHH", data[4:14])
    pos = 8 + hdr_len

    tempo_changes: list[tuple[int, float]] = []
    time_signatures: list[dict[str, int]] = []
    key_signatures: list[dict[str, int]] = []
    markers: list[dict[str, Any]] = []
    lyrics: list[dict[str, Any]] = []
    tracks_info: list[dict[str, Any]] = []
    max_tick = 0
    negative_deltas = 0

    for t_idx in range(ntrks):
        if pos + 8 > len(data):
            break
        chunk_id, chunk_len = struct.unpack(">4sI", data[pos:pos + 8])
        pos += 8
        chunk_end = min(len(data), pos + chunk_len)
        if chunk_id != b"MTrk":
            pos = chunk_end
            continue

        cur_tick = 0
        running_status = 0
        t_name = f"Track {t_idx}"
        channels: set[int] = set()
        programs: set[int] = set()
        cc_counts: dict[int, int] = {}
        active_notes: dict[tuple[int, int], int] = {}
        note_count = 0
        lyric_count = 0
        pitches: list[int] = []
        velocities: list[int] = []

        while pos < chunk_end:
            delta, pos = decode_vlq(data, pos)
            if delta < 0:
                negative_deltas += 1
            cur_tick += delta
            if pos >= chunk_end:
                break
            status = data[pos]
            if status & 0x80:
                pos += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            if status == 0xFF:
                meta_type = data[pos]
                pos += 1
                m_len, pos = decode_vlq(data, pos)
                payload = data[pos:pos + m_len]
                pos += m_len
                if meta_type == 0x03:
                    t_name = payload.decode("utf-8", errors="replace")
                elif meta_type == 0x05:
                    lyric_count += 1
                    lyrics.append({"track": t_idx, "tick": cur_tick, "text": payload.decode("utf-8", errors="replace")})
                elif meta_type == 0x06:
                    markers.append({"tick": cur_tick, "text": payload.decode("utf-8", errors="replace")})
                elif meta_type == 0x51 and len(payload) == 3:
                    us = int.from_bytes(payload, "big")
                    bpm = round(60_000_000.0 / max(1, us), 2)
                    tempo_changes.append((cur_tick, bpm))
                elif meta_type == 0x58 and len(payload) >= 2:
                    time_signatures.append({"tick": cur_tick, "numerator": payload[0], "denominator": 2 ** payload[1]})
                elif meta_type == 0x59 and len(payload) >= 2:
                    sf = struct.unpack("b", payload[0:1])[0]
                    key_signatures.append({"tick": cur_tick, "fifths": sf, "mode": payload[1]})
                elif meta_type == 0x2F:
                    pos = chunk_end
                    break
            elif status in (0xF0, 0xF7):
                sx_len, pos = decode_vlq(data, pos)
                pos += sx_len
            else:
                msg_type = status & 0xF0
                ch = status & 0x0F
                channels.add(ch)
                if msg_type in (0xC0, 0xD0):
                    d1 = data[pos]
                    pos += 1
                    if msg_type == 0xC0:
                        programs.add(d1)
                else:
                    d1, d2 = data[pos], data[pos + 1]
                    pos += 2
                    if msg_type == 0x90 and d2 > 0:
                        note_count += 1
                        pitches.append(d1)
                        velocities.append(d2)
                        key = (ch, d1)
                        active_notes[key] = active_notes.get(key, 0) + 1
                    elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                        key = (ch, d1)
                        if active_notes.get(key, 0) > 0:
                            active_notes[key] -= 1
                            if active_notes[key] == 0:
                                del active_notes[key]
                    elif msg_type == 0xB0:
                        cc_counts[d1] = cc_counts.get(d1, 0) + 1

        max_tick = max(max_tick, cur_tick)
        unclosed = sum(active_notes.values())
        tracks_info.append(
            {
                "index": t_idx,
                "name": t_name,
                "channels": sorted(channels),
                "programs": sorted(programs),
                "note_count": note_count,
                "pitch_min": min(pitches) if pitches else None,
                "pitch_max": max(pitches) if pitches else None,
                "velocity_min": min(velocities) if velocities else None,
                "velocity_max": max(velocities) if velocities else None,
                "cc_counts": {str(k): v for k, v in sorted(cc_counts.items())},
                "lyric_count": lyric_count,
                "unclosed_notes": unclosed,
            }
        )
        pos = chunk_end

    total_notes = sum(t["note_count"] for t in tracks_info)
    total_unclosed = sum(t["unclosed_notes"] for t in tracks_info)
    dur_sec = _compute_duration_seconds(max_tick, ppq, tempo_changes)

    return {
        "format": fmt,
        "track_count": len(tracks_info),
        "ppq": ppq,
        "total_ticks": max_tick,
        "duration_seconds": round(dur_sec, 3),
        "total_notes": total_notes,
        "unclosed_notes": total_unclosed,
        "negative_deltas": negative_deltas,
        "tempo_change_count": len(tempo_changes),
        "tempo_changes": [{"tick": t, "bpm": b} for t, b in tempo_changes],
        "time_signatures": time_signatures,
        "key_signatures": key_signatures,
        "markers": markers,
        "lyric_count": len(lyrics),
        "lyrics": lyrics,
        "tracks": tracks_info,
    }


def verify_midi(info: dict[str, Any]) -> list[str]:
    """Check SMF inspection output for structural and musical bugs."""
    issues: list[str] = []
    if info.get("format") != 1:
        issues.append(f"Expected SMF format 1, got {info.get('format')}.")
    if info.get("track_count", 0) < 1:
        issues.append("MIDI file contains no tracks.")
    if info.get("unclosed_notes", 0) != 0:
        issues.append(f"MIDI file has {info.get('unclosed_notes')} unclosed note(s).")
    if info.get("negative_deltas", 0) != 0:
        issues.append(f"MIDI file has {info.get('negative_deltas')} negative delta(s).")
    if not info.get("time_signatures"):
        issues.append("MIDI file is missing time signature meta events.")
    if not info.get("tempo_changes"):
        issues.append("MIDI file is missing tempo meta events.")
    for tr in info.get("tracks", []):
        if tr.get("note_count", 0) > 0:
            p_min = tr.get("pitch_min")
            p_max = tr.get("pitch_max")
            v_min = tr.get("velocity_min")
            v_max = tr.get("velocity_max")
            if p_min is None or p_min < 0 or p_max is None or p_max > 127:
                issues.append(f"Track {tr.get('index')} has out of range pitch bounds: {p_min}..{p_max}.")
            if v_min is None or v_min < 1 or v_max is None or v_max > 127:
                issues.append(f"Track {tr.get('index')} has out of range velocity bounds: {v_min}..{v_max}.")
    return issues


def decode_midi_notes(data: bytes) -> list[dict[str, Any]]:
    """Decode Standard MIDI File bytes into a sorted list of realized note dicts."""
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("Not a valid MIDI file (missing MThd header)")
    hdr_len, _, ntrks, _ = struct.unpack(">IHHH", data[4:14])
    pos = 8 + hdr_len
    notes: list[dict[str, Any]] = []

    for t_idx in range(ntrks):
        if pos + 8 > len(data):
            break
        chunk_id, chunk_len = struct.unpack(">4sI", data[pos:pos + 8])
        pos += 8
        chunk_end = min(len(data), pos + chunk_len)
        if chunk_id != b"MTrk":
            pos = chunk_end
            continue

        cur_tick = 0
        running_status = 0
        open_notes: dict[tuple[int, int, int], list[tuple[int, int]]] = {}

        while pos < chunk_end:
            delta, pos = decode_vlq(data, pos)
            cur_tick += delta
            if pos >= chunk_end:
                break
            status = data[pos]
            if status & 0x80:
                pos += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            if status == 0xFF:
                meta_type = data[pos]
                pos += 1
                m_len, pos = decode_vlq(data, pos)
                pos += m_len
                if meta_type == 0x2F:
                    pos = chunk_end
                    break
            elif status in (0xF0, 0xF7):
                sx_len, pos = decode_vlq(data, pos)
                pos += sx_len
            else:
                msg_type = status & 0xF0
                ch = status & 0x0F
                if msg_type in (0xC0, 0xD0):
                    pos += 1
                else:
                    d1, d2 = data[pos], data[pos + 1]
                    pos += 2
                    key = (t_idx, ch, d1)
                    if msg_type == 0x90 and d2 > 0:
                        open_notes.setdefault(key, []).append((cur_tick, d2))
                    elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                        queue = open_notes.get(key)
                        if queue:
                            t_on, vel = queue.pop(0)
                            notes.append(
                                {
                                    "track": t_idx,
                                    "channel": ch,
                                    "pitch": d1,
                                    "velocity": vel,
                                    "tick_on": t_on,
                                    "tick_off": cur_tick,
                                }
                            )
                            if not queue:
                                del open_notes[key]
        pos = chunk_end

    notes.sort(key=lambda n: (n["tick_on"], n["track"], n["channel"], n["pitch"]))
    return notes


def decode_midi_ccs(data: bytes, controllers: set[int] | None = None) -> list[dict[str, Any]]:
    """Decode Standard MIDI File bytes into a sorted list of control change dicts."""
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("Not a valid MIDI file (missing MThd header)")
    hdr_len, _, ntrks, _ = struct.unpack(">IHHH", data[4:14])
    pos = 8 + hdr_len
    events: list[dict[str, Any]] = []

    for t_idx in range(ntrks):
        if pos + 8 > len(data):
            break
        chunk_id, chunk_len = struct.unpack(">4sI", data[pos:pos + 8])
        pos += 8
        chunk_end = min(len(data), pos + chunk_len)
        if chunk_id != b"MTrk":
            pos = chunk_end
            continue

        cur_tick = 0
        running_status = 0
        while pos < chunk_end:
            delta, pos = decode_vlq(data, pos)
            cur_tick += delta
            if pos >= chunk_end:
                break
            status = data[pos]
            if status & 0x80:
                pos += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            if status == 0xFF:
                meta_type = data[pos]
                pos += 1
                m_len, pos = decode_vlq(data, pos)
                pos += m_len
                if meta_type == 0x2F:
                    pos = chunk_end
                    break
            elif status in (0xF0, 0xF7):
                sx_len, pos = decode_vlq(data, pos)
                pos += sx_len
            else:
                msg_type = status & 0xF0
                ch = status & 0x0F
                if msg_type in (0xC0, 0xD0):
                    pos += 1
                else:
                    d1, d2 = data[pos], data[pos + 1]
                    pos += 2
                    if msg_type == 0xB0 and (controllers is None or d1 in controllers):
                        events.append({"track": t_idx, "channel": ch, "tick": cur_tick, "controller": d1, "value": d2})
        pos = chunk_end

    events.sort(key=lambda e: (e["tick"], e["controller"]))
    return events


def inspect_midi(path: Union[str, Path]) -> dict[str, Any]:
    """Read and inspect a MIDI file from disk."""
    p = Path(path)
    info = parse_midi(p.read_bytes())
    info["path"] = str(p)
    info["size_bytes"] = p.stat().st_size
    return info
