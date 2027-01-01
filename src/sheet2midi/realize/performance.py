"""Main expressive performance compiler from ScoreIR to RealizedPerformance."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from ..profiles import InstrumentProfile, resolve_profile
from ..schema import Part, ScoreIR
from .dynamics import DynamicCurvePlanner, level_to_cc, level_to_velocity
from .ornaments import expand_arpeggio, expand_graces, expand_mordent, expand_trill, expand_turn
from .tempo import TempoMap
from .timeline import UnrolledMeasure, build_play_notes, unroll_part_measures
from .timestral_curves import (
    ExpressiveCurvePlan,
    generate_timestral_curves,
    load_timestral_forecaster,
)


@dataclass
class RealizedNote:
    tick_on: int
    tick_off: int
    channel: int
    pitch: int
    velocity: int


@dataclass
class RealizedCC:
    tick: int
    channel: int
    controller: int
    value: int


@dataclass
class RealizedLyric:
    tick: int
    text: str


@dataclass
class RealizedTrack:
    name: str
    channel: int
    program: int
    profile_name: str
    notes: list[RealizedNote] = field(default_factory=list)
    ccs: list[RealizedCC] = field(default_factory=list)
    lyrics: list[RealizedLyric] = field(default_factory=list)


@dataclass
class RealizedPerformance:
    title: str
    ppq: int
    total_ticks: int
    duration_seconds: float
    tempo_events: list[tuple[int, float]]
    time_sigs: list[tuple[int, int, int]]
    key_sigs: list[tuple[int, int, int]]
    markers: list[tuple[int, str]]
    tracks: list[RealizedTrack] = field(default_factory=list)


def _articulation_shape(arts: list[str], default_gate: float) -> tuple[float, int]:
    """Return (gate_ratio, velocity_delta) for a note's articulations."""
    gate = default_gate
    vel_delta = 0
    for art in arts:
        a = art.lower()
        if a == "staccatissimo":
            gate = min(gate, 0.32)
            vel_delta += 8
        elif a == "staccato":
            gate = min(gate, 0.50)
            vel_delta += 4
        elif a == "portato":
            gate = min(gate, 0.78)
        elif a == "tenuto":
            gate = max(gate, 0.99)
            vel_delta += 3
        elif a == "accent":
            vel_delta += 14
        elif a == "marcato":
            gate = min(gate, 0.72)
            vel_delta += 20
    return gate, vel_delta


def _q_to_tick(q: Fraction, ppq: int) -> int:
    return max(0, int(round(float(q) * ppq)))


def _clamp_midi(val: int) -> int:
    return max(0, min(127, int(val)))


def _clamp_vel(val: int) -> int:
    return max(1, min(127, int(val)))


def _collect_meta_events(
    unrolled: list[UnrolledMeasure],
    ppq: int,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    time_sigs: list[tuple[int, int, int]] = []
    key_sigs: list[tuple[int, int, int]] = []
    last_ts: tuple[int, int] | None = None
    last_ks: tuple[int, int] | None = None
    for um in unrolled:
        tick = _q_to_tick(um.global_start, ppq)
        ts_pair = (um.time_signature.numerator, um.time_signature.denominator)
        if ts_pair != last_ts:
            time_sigs.append((tick, ts_pair[0], ts_pair[1]))
            last_ts = ts_pair
        mode_byte = 1 if um.key_signature.mode.lower() == "minor" else 0
        ks_pair = (max(-7, min(7, um.key_signature.fifths)), mode_byte)
        if ks_pair != last_ks:
            key_sigs.append((tick, ks_pair[0], ks_pair[1]))
            last_ks = ks_pair
    if not time_sigs:
        time_sigs.append((0, 4, 4))
    if not key_sigs:
        key_sigs.append((0, 0, 0))
    return time_sigs, key_sigs


def _emit_auto_syncopated_lag_pedals(
    track: RealizedTrack,
    unrolled: list[UnrolledMeasure],
    play_notes: list,
    tempo_map: TempoMap,
    ppq: int,
    channel: int,
    total_q: Fraction,
) -> int:
    """Emit harmony aware syncopated lag CC64 sustain pedals for piano scores without written pedals."""
    if not play_notes:
        return 0

    all_spans = [
        (float(pn.onset), float(pn.onset + pn.duration), int(pn.pitch.midi) % 12)
        for pn in play_notes
    ]

    def _has_active_around(q_f: float, window_after: float = 0.5) -> bool:
        return any(on_f < q_f + window_after and off_f > q_f for on_f, off_f, _ in all_spans)

    def _has_sound_in(q_start: float, q_end: float) -> bool:
        return any(on_f < q_end and off_f > q_start for on_f, off_f, _ in all_spans)

    def _harmonic_change_at(q_f: float) -> float:
        prev_pcs = {pc for on_f, off_f, pc in all_spans if on_f < q_f and off_f > q_f - 2.0}
        next_pcs = {pc for on_f, off_f, pc in all_spans if on_f < q_f + 2.0 and off_f > q_f}
        union_pcs = prev_pcs | next_pcs
        if not union_pcs:
            return 0.0
        inter_pcs = prev_pcs & next_pcs
        return 1.0 - (len(inter_pcs) / len(union_pcs))

    def _lag_ticks(g_q: Fraction) -> tuple[int, int]:
        bpm_here = tempo_map.bpm_at(g_q)
        ticks_per_sec = (bpm_here / 60.0) * ppq
        up_lag = max(12, min(ppq // 10, int(round(0.024 * ticks_per_sec))))
        down_gap = max(24, min(ppq // 6, int(round(0.046 * ticks_per_sec))))
        return up_lag, down_gap

    emitted = 0
    pedal_down = False
    last_change_q = Fraction(-10)

    first_onset_q = min(pn.onset for pn in play_notes)
    if first_onset_q <= Fraction(1, 2):
        track.ccs.append(RealizedCC(tick=0, channel=channel, controller=64, value=127))
        emitted += 1
        pedal_down = True
        last_change_q = Fraction(0)
    else:
        bpm_here = tempo_map.bpm_at(first_onset_q)
        ticks_per_sec = (bpm_here / 60.0) * ppq
        catch_lag = max(8, min(ppq // 12, int(round(0.018 * ticks_per_sec))))
        track.ccs.append(
            RealizedCC(tick=_q_to_tick(first_onset_q, ppq) + catch_lag, channel=channel, controller=64, value=127)
        )
        emitted += 1
        pedal_down = True
        last_change_q = first_onset_q

    for um in unrolled:
        m_start = um.global_start
        m_len = um.length_quarters
        if m_start > Fraction(0):
            m_start_f = float(m_start)
            active_here = _has_active_around(m_start_f, window_after=0.75)
            prev_silent = not _has_sound_in(max(0.0, m_start_f - 1.0), m_start_f)
            if not active_here:
                if pedal_down:
                    track.ccs.append(RealizedCC(tick=_q_to_tick(m_start, ppq), channel=channel, controller=64, value=0))
                    emitted += 1
                    pedal_down = False
            elif prev_silent or not pedal_down:
                bpm_here = tempo_map.bpm_at(m_start)
                ticks_per_sec = (bpm_here / 60.0) * ppq
                catch_lag = max(8, min(ppq // 12, int(round(0.018 * ticks_per_sec))))
                track.ccs.append(
                    RealizedCC(tick=_q_to_tick(m_start, ppq) + catch_lag, channel=channel, controller=64, value=127)
                )
                emitted += 1
                pedal_down = True
                last_change_q = m_start
            else:
                up_lag, down_gap = _lag_ticks(m_start)
                tick = _q_to_tick(m_start, ppq)
                track.ccs.append(RealizedCC(tick=tick + up_lag, channel=channel, controller=64, value=0))
                track.ccs.append(RealizedCC(tick=tick + up_lag + down_gap, channel=channel, controller=64, value=127))
                emitted += 2
                pedal_down = True
                last_change_q = m_start

        # Mid measure pedal change on strong harmonic shifts in longer compound or duple meters
        if m_len >= Fraction(3):
            mid_q = m_start + (m_len / 2)
            if mid_q - last_change_q >= Fraction(3, 2):
                mid_f = float(mid_q)
                if _has_active_around(mid_f, window_after=0.75) and _harmonic_change_at(mid_f) > 0.55:
                    tick = _q_to_tick(mid_q, ppq)
                    if pedal_down:
                        up_lag, down_gap = _lag_ticks(mid_q)
                        track.ccs.append(RealizedCC(tick=tick + up_lag, channel=channel, controller=64, value=0))
                        track.ccs.append(
                            RealizedCC(tick=tick + up_lag + down_gap, channel=channel, controller=64, value=127)
                        )
                        emitted += 2
                    else:
                        bpm_here = tempo_map.bpm_at(mid_q)
                        ticks_per_sec = (bpm_here / 60.0) * ppq
                        catch_lag = max(8, min(ppq // 12, int(round(0.018 * ticks_per_sec))))
                        track.ccs.append(
                            RealizedCC(tick=tick + catch_lag, channel=channel, controller=64, value=127)
                        )
                        emitted += 1
                    pedal_down = True
                    last_change_q = mid_q

    if pedal_down:
        end_tick = max(_q_to_tick(total_q, ppq), 1)
        track.ccs.append(RealizedCC(tick=end_tick, channel=channel, controller=64, value=0))
        emitted += 1
    return emitted


def _realize_part(
    part: Part,
    profile: InstrumentProfile,
    unrolled: list[UnrolledMeasure],
    play_notes: list,
    slur_spans: list[tuple[Fraction, Fraction]],
    tempo_map: TempoMap,
    ppq: int,
    rng: random.Random,
    humanize: float,
    channel: int,
    profile_overridden: bool = False,
    curve_plan: ExpressiveCurvePlan | None = None,
    use_learned_pedal: bool = False,
    total_quarters: Fraction | None = None,
    piano_auto_pedal: bool = False,
    suppress_pedal: bool = False,
) -> RealizedTrack:
    if profile_overridden:
        program = profile.gm_program
        transpose = profile.transpose_semitones
    else:
        program = profile.gm_program if part.midi_program == 0 and profile.gm_program != 0 else part.midi_program
        transpose = profile.transpose_semitones if part.transpose_semitones == 0 and profile.transpose_semitones != 0 else part.transpose_semitones

    track = RealizedTrack(
        name=part.name,
        channel=channel,
        program=max(0, min(127, program)),
        profile_name=profile.name,
    )

    staff_count = max(1, part.staves)
    default_planner = DynamicCurvePlanner(part, unrolled, default_dynamic="mf")
    planners: dict[int, DynamicCurvePlanner] = {}
    for s in range(1, staff_count + 1):
        has_own = any(dm.staff == s for dm in part.dynamics)
        if has_own:
            planners[s] = DynamicCurvePlanner(part, unrolled, default_dynamic="mf", staff=s)
        else:
            planners[s] = default_planner

    # Initial controller values
    init_cc_val = level_to_cc(planners.get(1, default_planner).level_at(Fraction(0)))
    track.ccs.append(RealizedCC(tick=0, channel=channel, controller=7, value=100))
    track.ccs.append(RealizedCC(tick=0, channel=channel, controller=10, value=64))
    for cc_num in profile.cc_dynamics:
        track.ccs.append(RealizedCC(tick=0, channel=channel, controller=cc_num, value=init_cc_val))

    # Emit sustain pedal events (CC64): learned curve, written score lag pedal, or harmony aware auto lag pedal
    total_q = (
        total_quarters
        if total_quarters is not None
        else max((pn.onset + pn.duration for pn in play_notes), default=Fraction(0))
    )
    if suppress_pedal:
        pass
    elif (
        curve_plan is not None
        and curve_plan.piano_v2
        and use_learned_pedal
        and curve_plan.cc64_pedal_curve
        and profile.supports_pedal
    ):
        pedal_step = Fraction(1, 4)
        q_cur = Fraction(0)
        last_cc64: int | None = None
        while q_cur <= total_q:
            val = curve_plan.cc64_value_at(q_cur)
            if last_cc64 is None or abs(val - last_cc64) >= 4:
                track.ccs.append(RealizedCC(tick=_q_to_tick(q_cur, ppq), channel=channel, controller=64, value=val))
                last_cc64 = val
            q_cur += pedal_step
        end_tick = max(_q_to_tick(total_q, ppq), 1)
        if last_cc64 != 0:
            track.ccs.append(RealizedCC(tick=end_tick, channel=channel, controller=64, value=0))
    elif profile.supports_pedal and part.pedals:
        m_starts: dict[int, list[Fraction]] = {}
        for um in unrolled:
            m_starts.setdefault(um.measure.number, []).append(um.global_start)
        for pe in part.pedals:
            for ms in m_starts.get(pe.measure, []):
                g_q = ms + pe.onset
                tick = _q_to_tick(g_q, ppq)
                bpm_here = tempo_map.bpm_at(g_q)
                ticks_per_sec = (bpm_here / 60.0) * ppq
                if pe.kind == "down":
                    lag = max(8, min(ppq // 12, int(round(0.018 * ticks_per_sec)))) if tick > 0 else 0
                    track.ccs.append(RealizedCC(tick=tick + lag, channel=channel, controller=64, value=127))
                elif pe.kind == "up":
                    track.ccs.append(RealizedCC(tick=tick, channel=channel, controller=64, value=0))
                elif pe.kind == "change":
                    up_tick = tick + max(12, min(ppq // 10, int(round(0.024 * ticks_per_sec))))
                    down_tick = up_tick + max(24, min(ppq // 6, int(round(0.046 * ticks_per_sec))))
                    track.ccs.append(RealizedCC(tick=up_tick, channel=channel, controller=64, value=0))
                    track.ccs.append(RealizedCC(tick=down_tick, channel=channel, controller=64, value=127))
    elif profile.supports_pedal and piano_auto_pedal:
        _emit_auto_syncopated_lag_pedals(track, unrolled, play_notes, tempo_map, ppq, channel, total_q)

    # Emit CC68 Legato Footswitch spans for slurs
    if profile.use_cc68_legato and slur_spans:
        merged: list[tuple[Fraction, Fraction]] = []
        for s_q, e_q in sorted(slur_spans, key=lambda x: x[0]):
            if merged and s_q <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e_q))
            else:
                merged.append((s_q, e_q))
        for s_q, e_q in merged:
            st = _q_to_tick(s_q, ppq)
            et = _q_to_tick(e_q, ppq)
            if et > st:
                track.ccs.append(RealizedCC(tick=st, channel=channel, controller=68, value=127))
                track.ccs.append(RealizedCC(tick=et, channel=channel, controller=68, value=0))

    # Track last CC value emitted per controller to suppress redundant duplicates
    last_cc: dict[int, int] = {cc_num: init_cc_val for cc_num in profile.cc_dynamics}
    last_keyswitch: int | None = None

    # Group simultaneous arpeggiated notes
    skip_ids: set[str] = set()
    arp_groups: dict[tuple[str, int, Fraction], list] = {}
    for pn in play_notes:
        if "arpeggio" in pn.ornaments:
            arp_groups.setdefault((pn.voice, pn.staff, pn.onset), []).append(pn)

    # Enable staff melody weighting and subtle chord micro roll when humanized curve mode is active
    piano_human_active = (
        curve_plan is not None
        and profile.supports_pedal
        and (
            curve_plan.use_tempo_rubato
            or curve_plan.max_timing_quarters > 0.05
            or curve_plan.bloom_strength > 0.0
            or curve_plan.quantile_boost > 0.0
        )
    )
    # Always compute unique sorted pitches per onset for polyphonic piano chord voicing (baseline and Timestral)
    onset_pitches: dict[Fraction, list[int]] = {}
    if profile.supports_pedal:
        raw_groups: dict[Fraction, list[int]] = {}
        for pn in play_notes:
            raw_groups.setdefault(pn.onset, []).append(pn.pitch.midi)
        onset_pitches = {on_q: sorted(set(ps)) for on_q, ps in raw_groups.items()}

    for pn in play_notes:
        if pn.id in skip_ids:
            continue

        onset_q = pn.onset
        dur_q = pn.duration
        dyn_planner = planners.get(pn.staff, default_planner)
        dyn_lvl = dyn_planner.level_at(onset_q)
        spike_lvl = dyn_planner.spike_level_at(onset_q)
        vel_lvl = spike_lvl if spike_lvl is not None else dyn_lvl
        base_vel = level_to_velocity(vel_lvl)
        gate, vel_delta = _articulation_shape(pn.articulations, profile.default_gate)
        arts_low = {a.lower() for a in pn.articulations}
        p_group = onset_pitches.get(onset_q, [pn.pitch.midi]) if profile.supports_pedal else [pn.pitch.midi]
        n_voices = len(p_group)
        is_top_of_big_chord = profile.supports_pedal and n_voices >= 3 and pn.pitch.midi == p_group[-1]
        if pn.slurred_from_prev and "accent" not in arts_low and "marcato" not in arts_low and not is_top_of_big_chord:
            vel_delta -= 4
        if curve_plan is not None:
            is_melody_voice = (
                (part.staves >= 2 and pn.staff == 1 and pn.pitch.midi == p_group[-1])
                or (part.staves < 2 and pn.pitch.midi == p_group[-1])
            )
        else:
            is_melody_voice = (
                (part.staves >= 2 and pn.staff == 1 and pn.pitch.midi == p_group[-1])
                or (part.staves < 2 and pn.pitch.midi == p_group[-1])
            )
        if curve_plan is not None:
            if curve_plan.piano_touch_v4 and profile.supports_pedal:
                if is_melody_voice:
                    vel_delta += curve_plan.velocity_delta_at(onset_q)
                else:
                    vel_delta += curve_plan.accomp_velocity_delta_at(onset_q)
            elif curve_plan.dual_voice_velocity and profile.supports_pedal:
                if is_melody_voice:
                    vel_delta += round(1.15 * curve_plan.velocity_delta_at(onset_q))
                else:
                    vel_delta += round(0.85 * curve_plan.accomp_velocity_delta_at(onset_q))
            elif piano_human_active and part.staves >= 2:
                raw_v = curve_plan.velocity_delta_at(onset_q)
                vel_delta += round(1.20 * raw_v) if pn.staff == 1 else round(0.50 * raw_v)
            else:
                vel_delta += curve_plan.velocity_delta_at(onset_q)
        if profile.supports_pedal and n_voices >= 2:
            if curve_plan is not None and curve_plan.piano_touch_v4:
                # Let the V4 model own two hand voicing directly; keep only a light inner chord cushion
                if n_voices >= 3 and pn.pitch.midi != p_group[-1] and pn.pitch.midi != p_group[0]:
                    vel_delta -= 3
            else:
                chord_cushion = max(0, (n_voices - 2) * 3)
                if pn.pitch.midi == p_group[-1]:
                    vel_delta += 4 if (part.staves >= 2 and pn.staff == 1) else 3
                elif n_voices >= 3 and pn.pitch.midi == p_group[0]:
                    vel_delta -= 5 + chord_cushion
                elif n_voices >= 3:
                    vel_delta -= 8 + chord_cushion
                else:
                    vel_delta -= 7 if pn.staff >= 2 else 6

        # Optional keyswitch before note onset
        if profile.keyswitches:
            ks_art = next((a for a in pn.articulations if a in profile.keyswitches), None)
            if ks_art is None and pn.slurred_from_prev and "legato" in profile.keyswitches:
                ks_art = "legato"
            elif ks_art is None and "sustain" in profile.keyswitches:
                ks_art = "sustain"
            if ks_art is not None:
                ks_pitch = profile.keyswitches[ks_art]
                if ks_pitch != last_keyswitch:
                    ks_tick = max(0, _q_to_tick(onset_q, ppq) - 10)
                    track.notes.append(RealizedNote(tick_on=ks_tick, tick_off=ks_tick + 20, channel=channel, pitch=ks_pitch, velocity=100))
                    last_keyswitch = ks_pitch

        # Expand grace notes
        grace_evs, main_onset_q, main_dur_q = expand_graces(
            onset_q,
            dur_q,
            pn.graces,
            principal_midi=pn.pitch.midi,
            pre_beat_acciaccatura=profile.supports_pedal,
        )
        g_shift = curve_plan.timing_tick_delta_at(onset_q, ppq) if curve_plan is not None else 0
        for g_midi, g_on, g_dur, g_scale in grace_evs:
            t_on = max(0, _q_to_tick(g_on, ppq) + g_shift)
            t_off = max(t_on + 12, _q_to_tick(g_on + g_dur, ppq) + g_shift)
            vel = _clamp_vel(round(base_vel * g_scale))
            track.notes.append(
                RealizedNote(tick_on=t_on, tick_off=t_off, channel=channel, pitch=_clamp_midi(g_midi + transpose), velocity=vel)
            )

        # Emit lyric meta event when present
        if pn.lyric:
            track.lyrics.append(RealizedLyric(tick=_q_to_tick(main_onset_q, ppq), text=pn.lyric))

        # Apply caesura or breath gap shortening
        if pn.caesura_after:
            gap = min(main_dur_q / Fraction(2), max(profile.breath_gap_quarters * 2, Fraction(1, 4)))
            main_dur_q = max(Fraction(1, 32), main_dur_q - gap)
        elif pn.breath_after:
            gap = min(main_dur_q / Fraction(2), profile.breath_gap_quarters)
            main_dur_q = max(Fraction(1, 32), main_dur_q - gap)
        elif (
            curve_plan is not None
            and curve_plan.phrase_breath_quarters > 0.0
            and not pn.slurred_to_next
            and pn.slurred_from_prev
            and main_dur_q >= Fraction(1, 2)
        ):
            auto_gap = min(main_dur_q / Fraction(3), Fraction(curve_plan.phrase_breath_quarters).limit_denominator(64))
            main_dur_q = max(Fraction(1, 16), main_dur_q - auto_gap)

        # Handle chord arpeggio ornament
        arp_key = (pn.voice, pn.staff, pn.onset)
        if arp_key in arp_groups and len(arp_groups[arp_key]) > 1:
            group = arp_groups[arp_key]
            for other in group:
                skip_ids.add(other.id)
            staggered = expand_arpeggio([g.pitch for g in group], main_onset_q, main_dur_q)
            for s_midi, s_on, s_dur in staggered:
                t_on = _q_to_tick(s_on, ppq)
                t_off = max(t_on + 15, _q_to_tick(s_on + s_dur * Fraction(round(gate * 100), 100), ppq))
                track.notes.append(
                    RealizedNote(
                        tick_on=t_on,
                        tick_off=t_off,
                        channel=channel,
                        pitch=_clamp_midi(s_midi + transpose),
                        velocity=_clamp_vel(base_vel + vel_delta),
                    )
                )
            continue

        # Expand single note ornaments (trill, turn, mordent)
        bpm_now = tempo_map.bpm_at(main_onset_q)
        orn_events: list[tuple[int, Fraction, Fraction]]
        if "trill" in pn.ornaments:
            orn_events = expand_trill(pn.pitch.midi, main_onset_q, main_dur_q, pn.key_fifths, bpm_now)
        elif "turn" in pn.ornaments:
            orn_events = expand_turn(pn.pitch.midi, main_onset_q, main_dur_q, pn.key_fifths, inverted=False)
        elif "inverted_turn" in pn.ornaments:
            orn_events = expand_turn(pn.pitch.midi, main_onset_q, main_dur_q, pn.key_fifths, inverted=True)
        elif "mordent" in pn.ornaments:
            orn_events = expand_mordent(pn.pitch.midi, main_onset_q, main_dur_q, pn.key_fifths, inverted=False)
        elif "inverted_mordent" in pn.ornaments:
            orn_events = expand_mordent(pn.pitch.midi, main_onset_q, main_dur_q, pn.key_fifths, inverted=True)
        else:
            orn_events = [(pn.pitch.midi, main_onset_q, main_dur_q)]

        is_ornamented = len(orn_events) > 1
        for o_idx, (o_midi, o_on, o_dur) in enumerate(orn_events):
            t_on = _q_to_tick(o_on, ppq)
            raw_len = max(1, _q_to_tick(o_dur, ppq))
            if is_ornamented and o_idx < len(orn_events) - 1:
                note_len = raw_len + max(0, profile.legato_overlap_ticks // 2)
            else:
                note_len = max(12, round(raw_len * (1.0 if is_ornamented else gate)))
                if curve_plan is not None and not is_ornamented:
                    if curve_plan.piano_touch_v4 and profile.supports_pedal:
                        a_sc = curve_plan.articulation_scale_at(onset_q)
                        if is_melody_voice:
                            lo_sc, hi_sc = (0.82, 1.35) if pn.slurred_to_next else (0.58, 1.40)
                        else:
                            # Keep accompaniment and left hand bass notes sustaining warmly under pedal
                            lo_sc = 0.88 if o_dur >= Fraction(1) else 0.80
                            hi_sc = 1.35
                        a_sc = max(lo_sc, min(hi_sc, a_sc))
                        note_len = max(12, round(note_len * a_sc))
                    elif not pn.slurred_to_next:
                        note_len = max(12, round(note_len * curve_plan.articulation_scale_at(onset_q)))
                if pn.slurred_to_next and o_idx == len(orn_events) - 1 and not pn.breath_after and not pn.caesura_after:
                    if curve_plan is not None and curve_plan.piano_touch_v4 and profile.supports_pedal:
                        # Allow learned articulation release length to breathe even inside slurred phrases
                        note_len = max(12, note_len)
                    else:
                        note_len = max(note_len, raw_len + profile.legato_overlap_ticks)
            t_off = t_on + note_len

            vel = base_vel + vel_delta
            if is_ornamented and o_idx > 0:
                vel = round(vel * 0.92)

            if humanize > 0.0:
                amt = max(0.0, min(1.0, humanize))
                vel += round(rng.uniform(-6.0, 6.0) * amt)
                t_shift = round(rng.uniform(-14.0, 14.0) * amt) if not is_ornamented else 0
                if (
                    curve_plan is None
                    and profile.supports_pedal
                    and not is_ornamented
                ):
                    # Pure stdlib piano touch: warm left hand sustain under pedal plus subtle chord micro roll
                    if (
                        not suppress_pedal
                        and not is_melody_voice
                        and "staccato" not in arts_low
                        and "staccatissimo" not in arts_low
                    ):
                        min_warm = round(raw_len * (0.88 if o_dur >= Fraction(1) else 0.80))
                        note_len = max(note_len, min_warm)
                    if len(p_group) >= 2:
                        rank = p_group.index(pn.pitch.midi)
                        max_roll = 18.0 * amt
                        step_roll = max_roll / max(1, len(p_group) - 1)
                        t_shift += round(rank * step_roll)
                t_on = max(0, t_on + t_shift)
                t_off = max(t_on + 12, t_off + t_shift)

            if curve_plan is not None and not is_ornamented:
                c_shift = curve_plan.timing_tick_delta_at(o_on, ppq)
                if curve_plan.piano_v2 and profile.supports_pedal:
                    if curve_plan.hand_asynchrony_scale > 0.0:
                        a_ticks = max(0, curve_plan.hand_asynchrony_ticks_at(o_on, ppq))
                        scale = 0.5 if len(p_group) >= 2 else 0.25
                        if is_melody_voice:
                            c_shift += round(scale * a_ticks)
                        else:
                            c_shift -= round(scale * a_ticks)
                    t_on = max(0, t_on + c_shift)
                    t_off = max(t_on + 16, t_off + c_shift)
                else:
                    if piano_human_active:
                        p_group = onset_pitches.get(onset_q, [pn.pitch.midi])
                        if len(p_group) >= 2:
                            rank = p_group.index(pn.pitch.midi)
                            roll_ticks = min(24, int(round(rank * 6 * max(0.4, curve_plan.strength))))
                            c_shift += roll_ticks + rng.randint(-4, 4)
                    t_on = max(0, t_on + c_shift)
                    t_off = max(t_on + 16 if piano_human_active else t_on + 12, t_off + c_shift)

            track.notes.append(
                RealizedNote(
                    tick_on=t_on,
                    tick_off=t_off,
                    channel=channel,
                    pitch=_clamp_midi(o_midi + transpose),
                    velocity=_clamp_vel(vel),
                )
            )

        # Sample continuous CC dynamics across the note
        cc_samples = dyn_planner.sample_note_cc(main_onset_q, main_onset_q + main_dur_q, sustained=profile.sustained)
        has_fp_at_onset = any(abs(fp_q - main_onset_q) <= Fraction(1, 32) for fp_q in dyn_planner._fp_points)
        if (
            curve_plan is not None
            and curve_plan.bloom_strength > 0.0
            and profile.sustained
            and main_dur_q >= Fraction(3, 4)
            and not has_fp_at_onset
            and "accent" not in arts_low
            and "marcato" not in arts_low
            and "staccato" not in arts_low
            and "staccatissimo" not in arts_low
        ):
            bloom_pts = ((0.0, -7.0), (0.28, 1.0), (0.62, 5.0), (0.92, -5.0))
            bloom_samples: list[tuple[Fraction, int]] = []
            for frac, b_delta in bloom_pts:
                sq = main_onset_q + main_dur_q * Fraction(frac).limit_denominator(64)
                base_cc = level_to_cc(dyn_planner.level_at(sq))
                cc_val = max(1, min(127, int(round(base_cc + curve_plan.cc_delta_at(sq) + b_delta * curve_plan.bloom_strength))))
                bloom_samples.append((sq, cc_val))
            for sample_q, cc_val in bloom_samples:
                tick = _q_to_tick(sample_q, ppq)
                for cc_num in profile.cc_dynamics:
                    if abs(cc_val - last_cc.get(cc_num, -10)) >= 2:
                        track.ccs.append(RealizedCC(tick=tick, channel=channel, controller=cc_num, value=cc_val))
                        last_cc[cc_num] = cc_val
        else:
            if curve_plan is not None and not cc_samples and (profile.sustained or main_dur_q >= Fraction(1, 2)):
                cc_samples = [(main_onset_q, level_to_cc(dyn_planner.level_at(main_onset_q)))]
            for sample_q, cc_val in cc_samples:
                if curve_plan is not None:
                    cc_val = max(1, min(127, cc_val + curve_plan.cc_delta_at(sample_q)))
                tick = _q_to_tick(sample_q, ppq)
                for cc_num in profile.cc_dynamics:
                    if abs(cc_val - last_cc.get(cc_num, -10)) >= 2:
                        track.ccs.append(RealizedCC(tick=tick, channel=channel, controller=cc_num, value=cc_val))
                        last_cc[cc_num] = cc_val

    # Deduplicate simultaneous unison piano pitches so multi voice scores never double fire one key
    if profile.supports_pedal and len(track.notes) > 1:
        ordered = sorted(track.notes, key=lambda n: (n.tick_on, n.pitch, -n.velocity, -n.tick_off))
        deduped: list[RealizedNote] = []
        for note in ordered:
            is_merged = False
            for prev in reversed(deduped):
                if note.tick_on - prev.tick_on > 24:
                    break
                if prev.pitch == note.pitch and prev.channel == note.channel:
                    prev.tick_off = max(prev.tick_off, note.tick_off)
                    prev.velocity = max(prev.velocity, note.velocity)
                    is_merged = True
                    break
            if not is_merged:
                deduped.append(note)
        track.notes = deduped

    return track


def realize_score(
    score: ScoreIR,
    ppq: int = 960,
    profile_overrides: dict[str, str] | None = None,
    humanize: float = 0.0,
    seed: int = 42,
    default_bpm: float | None = None,
    curve_model: str | None = None,
    curve_strength: float = 0.5,
    curve_quantile: float = 0.5,
    curve_device: str = "cpu",
    curve_style_id: int = 0,
    curve_anchor: float = 0.65,
    curve_temperature: float = 0.0,
    curve_rubato: float = 1.0,
    curve_bloom: float = 0.0,
    curve_breath: float = 0.0,
    curve_quantile_boost: float = 0.0,
    curve_init_context: int | None = None,
    curve_forecaster: Any = None,
    curve_dual_voice: bool = False,
    curve_piano_v2: bool = False,
    curve_style_profile: tuple[float, float, float, float] | None = None,
    curve_phrase_intensity: float = 0.0,
    curve_hand_asynchrony: float = 1.0,
    curve_use_learned_pedal: bool = False,
    curve_genre: str | None = None,
    curve_piano_touch_v4: bool = False,
    curve_agogic_delay: float = 0.0,
    piano_auto_pedal: bool = False,
    suppress_pedal: bool = False,
) -> RealizedPerformance:
    """Compile a ScoreIR into a RealizedPerformance ready for SMF Type 1 export."""
    if not score.parts:
        return RealizedPerformance(
            title=score.title,
            ppq=ppq,
            total_ticks=0,
            duration_seconds=0.0,
            tempo_events=[(0, default_bpm or 100.0)],
            time_sigs=[(0, 4, 4)],
            key_sigs=[(0, 0, 0)],
            markers=[],
            tracks=[],
        )

    overrides = profile_overrides or {}
    rng = random.Random(seed)

    # Pre unroll all parts and build play notes so shared fermatas and caesuras are merged once globally
    prepared: list[tuple[Part, list[UnrolledMeasure], list, list[tuple[Fraction, Fraction]]]] = []
    raw_fermatas: list[tuple[Fraction, Fraction]] = []
    raw_caesuras: list[tuple[Fraction, Fraction]] = []
    for part in score.parts:
        unrolled = unroll_part_measures(part.measures)
        play_notes, slur_spans = build_play_notes(part, unrolled)
        prepared.append((part, unrolled, play_notes, slur_spans))
        for pn in play_notes:
            if "fermata" in pn.ornaments:
                raw_fermatas.append((pn.onset, pn.onset + pn.duration))
            if pn.caesura_after:
                tail_len = min(pn.duration / Fraction(2), Fraction(1, 4))
                raw_caesuras.append((pn.onset + pn.duration - tail_len, pn.onset + pn.duration))

    lead_unrolled = prepared[0][1]
    tempo_map = TempoMap(score, lead_unrolled, default_bpm=default_bpm)
    merged_fermatas: list[tuple[Fraction, Fraction]] = []
    if raw_fermatas:
        raw_fermatas.sort(key=lambda sp: sp[0])
        merged_fermatas = [raw_fermatas[0]]
        for s_q, e_q in raw_fermatas[1:]:
            prev_s, prev_e = merged_fermatas[-1]
            if s_q <= prev_e + Fraction(1, 32):
                merged_fermatas[-1] = (prev_s, max(prev_e, e_q))
            else:
                merged_fermatas.append((s_q, e_q))
        for s_q, e_q in merged_fermatas:
            tempo_map.apply_fermata(s_q, e_q, ratio=0.48)
    for ts_q, te_q in raw_caesuras:
        if all(te_q <= fs_q or ts_q >= fe_q for fs_q, fe_q in merged_fermatas):
            tempo_map.apply_fermata(ts_q, te_q, ratio=0.38)

    time_sigs, key_sigs = _collect_meta_events(lead_unrolled, ppq)

    # Auto allocate non colliding non percussion MIDI channels
    channel_pool = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    used_channels: set[int] = set()

    tracks: list[RealizedTrack] = []
    max_tick = _q_to_tick(tempo_map.total_quarters, ppq)

    active_forecaster = curve_forecaster
    use_curve_model = curve_model is not None or curve_forecaster is not None
    if use_curve_model and active_forecaster is None:
        active_forecaster = load_timestral_forecaster(curve_model or "timestral-5m", device=curve_device)

    for idx, (part, unrolled, play_notes, slur_spans) in enumerate(prepared):
        pref_ch = max(0, min(15, part.midi_channel))
        if pref_ch != 9 and pref_ch not in used_channels:
            channel = pref_ch
        else:
            free = next((c for c in channel_pool if c not in used_channels), None)
            channel = free if free is not None else channel_pool[idx % len(channel_pool)]
        used_channels.add(channel)

        profile_overridden = part.id in overrides or "*" in overrides
        prof_name = overrides.get(part.id) or overrides.get("*") or part.instrument
        profile = resolve_profile(prof_name)
        curve_plan: ExpressiveCurvePlan | None = None
        if use_curve_model:
            part_dyn = DynamicCurvePlanner(part, unrolled, default_dynamic="mf")
            curve_plan = generate_timestral_curves(
                play_notes,
                slur_spans,
                part_dyn,
                tempo_map.total_quarters,
                model_name=curve_model or "timestral-5m",
                strength=curve_strength,
                quantile=curve_quantile,
                device=curve_device,
                forecaster=active_forecaster,
                instrument=part.instrument,
                style_id=curve_style_id,
                tempo_source=tempo_map,
                context_anchor=curve_anchor,
                temperature=curve_temperature,
                rubato_scale=curve_rubato,
                bloom_strength=curve_bloom,
                phrase_breath_quarters=curve_breath,
                quantile_boost=curve_quantile_boost,
                init_context=curve_init_context,
                seed=seed + idx,
                dual_voice_velocity=curve_dual_voice,
                piano_v2=curve_piano_v2,
                style_profile=curve_style_profile,
                phrase_intensity=curve_phrase_intensity,
                hand_asynchrony_scale=curve_hand_asynchrony,
                genre=curve_genre,
                piano_touch_v4=curve_piano_touch_v4,
                agogic_delay=curve_agogic_delay,
            )
            if idx == 0 and curve_plan.use_tempo_rubato:
                tempo_map.apply_rubato_curve(curve_plan.tempo_rubato_multipliers())
        track = _realize_part(
            part,
            profile,
            unrolled,
            play_notes,
            slur_spans,
            tempo_map,
            ppq,
            rng,
            humanize,
            channel=channel,
            profile_overridden=profile_overridden,
            curve_plan=curve_plan,
            use_learned_pedal=curve_use_learned_pedal,
            total_quarters=tempo_map.total_quarters,
            piano_auto_pedal=piano_auto_pedal,
            suppress_pedal=suppress_pedal,
        )
        if track.notes:
            max_tick = max(max_tick, max(n.tick_off for n in track.notes))
        tracks.append(track)

    tempo_events = [(_q_to_tick(q, ppq), bpm) for q, bpm in tempo_map.events]
    markers = [(_q_to_tick(q, ppq), text) for q, text in tempo_map.markers]
    duration_sec = tempo_map.quarters_to_seconds(Fraction(max_tick, ppq))

    return RealizedPerformance(
        title=score.title,
        ppq=ppq,
        total_ticks=max_tick,
        duration_seconds=duration_sec,
        tempo_events=tempo_events,
        time_sigs=time_sigs,
        key_sigs=key_sigs,
        markers=markers,
        tracks=tracks,
    )
