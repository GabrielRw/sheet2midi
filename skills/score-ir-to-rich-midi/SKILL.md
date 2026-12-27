---
name: score-ir-to-rich-midi
description: Compile a verified ScoreIR JSON or MusicXML file into expressive SMF Type 1 rich MIDI with tempo curves, continuous dynamics, slurs, articulations, ornaments, and pedal events.
---

# ScoreIR to Rich MIDI Workflow

Use this workflow once a score has passed `sheet2midi validate` with zero errors.

## Steps

1. **Choose the right instrument profile**
   * Built in profiles: `piano`, `trumpet_bb`, `trumpet_c`, `violin`, `viola`, `cello`, `flute`, `oboe`, `clarinet_bb`, `horn_f`, `trombone`, `guitar`, `choir`, `general`.
   * Confirm concert pitch transposition for transposing instruments (`trumpet_bb` shifts `-2` semitones, `clarinet_bb` shifts `-2`, `horn_f` shifts `-7`).
   * Use `--profile <name>` on the CLI to override all parts, or supply a custom JSON profile for sample libraries that require keyswitches.

2. **Compile to SMF Type 1 MIDI**
   * Run:
     `sheet2midi convert score.json -o output.mid --strict --ppq 960`
   * Optional flags:
     * `--bpm <float>`: override initial tempo when the score lacks a metronome mark.
     * `--humanize <0.0..1.0>`: add deterministic micro timing and subtle velocity variation.
     * `--save-ir <path>`: persist the parsed ScoreIR when converting directly from MusicXML or PDF.

3. **Audit the generated MIDI**
   * Run:
     `sheet2midi inspect output.mid`
   * Verify every quality gate:
     * `SMF Format 1` with Track 0 as Conductor and one track per instrument part.
     * `Unclosed notes: 0` (no stuck notes).
     * `Tempo events` reflect tempo words, `rit.`/`accel.` ramps, and fermata holds.
     * `vel` range spans multiple values reflecting dynamics, accents, and phrasing.
     * `cc` counts include `CC11` (and `CC1` on sustained winds/strings, `CC68` on slurred winds/strings, `CC64` on piano scores with pedal).

4. **Optional audio preview**
   * If FluidSynth and a GM SoundFont (`.sf2`) are installed, call `sheet2midi.midi.render_wav_preview("output.mid", "preview.wav", soundfont="path/to/soundfont.sf2")` and listen for natural phrasing, balanced dynamics, clean trills, and smooth legato transitions.
