---
name: sheet-to-score-ir
description: Convert any sheet music PDF, scan, MusicXML, or TrompetBox catalog entry into a verified ScoreIR JSON file with exact rational timing and expressive markings.
---

# Sheet Music to ScoreIR Workflow

Use this workflow whenever digitizing a PDF, image scan, or digital score into canonical `ScoreIR` JSON before rendering MIDI.

## Steps

1. **Inspect the input source**
   * If you already have `.musicxml`, `.mxl`, or `.xml`, pass it directly to `sheet2midi validate`.
   * If you have a PDF or image scan, render pages to high resolution PNG first:
     `sheet2midi render-pdf input.pdf -o work/pages --dpi 300 --crop-systems`
   * Always visually inspect the rendered page images before trusting any automated note output. Never transcribe from memory.

2. **Run initial OMR extraction**
   * Run the neural or classical OMR backend to create a draft ScoreIR:
     `sheet2midi omr input.pdf -o work/draft.json --backend auto`
   * If a dense line loses notes or merges tuplets, rerun OMR on the cropped system strip inside `work/pages/strips/`.

3. **Run the Vision grounded repair pass**
   * Compare each rendered measure image against `work/draft.json`.
   * OMR engines frequently miss expressive symbols. Check and record every:
     * Dynamic marking (`ppp` through `fff`, `sfz`, `fp`)
     * Hairpin span (`cresc`, `dim`)
     * Slur start and end anchor IDs
     * Articulation (`staccato`, `staccatissimo`, `tenuto`, `accent`, `marcato`, `portato`)
     * Ornament (`trill`, `turn`, `inverted_turn`, `mordent`, `inverted_mordent`, `fermata`, `arpeggio`)
     * Grace note (`slash` true for acciaccatura, false for appoggiatura)
     * Tempo change word (`Allegro`, `rit.`, `rall.`, `stringendo`, `a tempo`)
     * Repeat barlines, voltas, `da_capo`, `dal_segno`, `fine`, `coda`, and key signature changes
     * Pedal events (`down`, `up`, `change`) for piano scores
   * Write a structured patch JSON and apply it:
     `sheet2midi patch work/draft.json --patch work/patch.json -o work/score.json`

4. **Validate musical invariants**
   * Run:
     `sheet2midi validate work/score.json`
   * Resolve every reported `ERROR` before continuing:
     * `BEAT_SUM`: fix missing rests, dropped notes, or wrong tuplet durations so every voice sums to the active meter.
     * `SLUR_ANCHOR` / `SLUR_ORDER`: verify slur event IDs exist and start precedes end.
     * `DYN_MEASURE` / `HAIRPIN_MEASURE` / `HAIRPIN_ORDER`: verify anchors fall within existing measures.
   * Review warnings (`RANGE`, `DOUBLE_ACC`, `TIE_ORPHAN_STOP`, `TIE_DANGLING_START`, `LARGE_LEAP`) against the original scan image.

5. **Optional round trip visual check**
   * If Verovio or MuseScore is installed, export MusicXML and render SVG pages using `sheet2midi.verify.audit_render.render_audit_svg`.
   * Visually compare rendered measures back against the source scan image to catch wrong accidentals or missing bars before exporting MIDI.
