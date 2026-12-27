---
name: score-ir-to-rich-midi
description: Compile a verified ScoreIR JSON or MusicXML file into expressive SMF Type 1 rich MIDI with tempo curves, continuous dynamics, slurs, articulations, ornaments, and pedal events.
---

# ScoreIR to Rich MIDI Workflow

Use this workflow once a score has passed `sheet2midi validate` with zero errors.

## Steps

1. **Choose the right instrument profile**
   * Run `sheet2midi profiles` (or `sheet2midi profiles --json`) to inspect all built in profiles (`piano`, `trumpet_bb`, `trumpet_c`, `violin`, `viola`, `cello`, `flute`, `oboe`, `clarinet_bb`, `horn_f`, `trombone`, `guitar`, `choir`, `general`).
   * Confirm concert pitch transposition for transposing instruments (`trumpet_bb` shifts `-2` semitones, `clarinet_bb` shifts `-2`, `horn_f` shifts `-7`).
   * Use `--profile <name>` on the CLI to override all parts (including both GM program and transposition), or supply a custom JSON profile for sample libraries that require keyswitches.
   * For multi part scores, distinct non percussion MIDI channels are allocated automatically when parts collide.

2. **Compile to SMF Type 1 MIDI**
   * Single file:
     `sheet2midi convert score.json -o output.mid --strict --ppq 960`
   * Directory batch conversion with summary report:
     `sheet2midi batch scores/ -o midi_out/ --pattern "*.musicxml" --strict --report midi_out/summary.json`
   * Optional flags:
     * `--bpm <float>`: override initial tempo when the score lacks a metronome mark.
     * `--humanize <0.0..1.0>`: add deterministic micro timing and subtle velocity variation.
     * `--curve-model timestral-5m`: generate bounded expressive curves (`log_ioi_ratio`, `onset_micro_offset`, `velocity_residual`, `articulation_ratio`, `cc11_envelope_residual`) using rolling phrase windows (accepts a Timestral alias or a local fine tuned checkpoint directory).
     * `--curve-strength <0.0..1.0>`: scale Timestral curve intensity (default `0.5`).
     * `--curve-quantile <0.01..0.99>`: select forecast quantile (default `0.5`).
     * `--curve-style <int>`: select performer style ID for fine tuned checkpoints (default `0`).
     * `--curve-device <cpu|mps|cuda>`: choose inference device (default `cpu`).
     * `--save-ir <path>`: persist the parsed ScoreIR when converting directly from MusicXML or PDF.
   * Key realization guarantees:
     * Partial chord ties stay isolated per pitch (`Pitch.tie_start` / `Pitch.tie_stop`).
     * Grand staff piano dynamics and hairpins apply independently per staff.
     * `sf`, `sfz`, `fz`, `rf`, `rfz`, and `sffz` spike only the accented onset velocity without raising the ambient dynamic level.
     * Legato overlap extends only on `slurred_to_next` notes so the final note of a slur releases cleanly.
     * Shared fermatas across multiple parts slow the global tempo map once.

3. **Audit the generated MIDI**
   * Run:
     `sheet2midi inspect output.mid`
   * Run `sheet2midi doctor` if optional preview tools are missing.
   * Programmatic verification runs automatically during `convert` and `batch` via `sheet2midi.midi.verify_midi(info)`.
   * Verify every quality gate:
     * `SMF Format 1` with Track 0 as Conductor and one track per instrument part.
     * `Unclosed notes: 0` (no stuck notes).
     * `Tempo events` reflect tempo words, `rit.`/`accel.` ramps, `meno mosso` / `più mosso` steps, negated tempo guards, and fermata holds.
     * `vel` range spans multiple values reflecting dynamics, accents, and phrasing.
     * `cc` counts include `CC11` (and `CC1` on sustained winds/strings, `CC68` on slurred winds/strings, `CC64` on piano scores with pedal).
     * `Lyrics` reports encoded `0xFF 0x05` lyric meta events when present.

4. **Optional audio preview**
   * If FluidSynth and a GM SoundFont (`.sf2`) are installed, call `sheet2midi.midi.render_wav_preview("output.mid", "preview.wav", soundfont="path/to/soundfont.sf2")` and listen for natural phrasing, balanced dynamics, clean trills, and smooth legato transitions.
