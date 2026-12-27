---
name: sheet-to-score-ir
description: Convert any sheet music PDF, scan, or MusicXML file into a verified ScoreIR JSON file with exact rational timing and expressive markings.
---

# Sheet Music to ScoreIR Workflow

Use this workflow whenever digitizing a PDF, image scan, or digital score into canonical `ScoreIR` JSON before rendering MIDI.

## Steps

1. **Check available tools and inspect the source**
   * Run `sheet2midi doctor` once to confirm which PDF renderers, OMR engines, and audit renderers are installed.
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
   * For automated Vision repair using Pixtral / Mistral Vision (requires `MISTRAL_API_KEY`):
     `sheet2midi repair work/draft.json --images work/pages/strips -o work/score.json --save-patch work/patch.json --max-passes 2`
   * Or write a structured patch JSON manually and apply it:
     `sheet2midi patch work/draft.json --patch work/patch.json -o work/score.json`
   * Patch schema example matching `apply_vision_patch()`:

```json
{
  "title": "Sample Study",
  "composer": "Composer Name",
  "tempo_marks": [
    { "measure": 1, "onset": 0, "bpm": 112, "text": "Allegro" }
  ],
  "parts": [
    {
      "id": "P1",
      "measures": [
        { "number": 8, "repeat_end": true, "repeat_times": 2, "volta": [1] }
      ],
      "event_updates": [
        {
          "id": "P1_m1_n1",
          "articulations": ["accent"],
          "ornaments": ["trill"],
          "breath_after": false
        }
      ],
      "slurs": [
        { "start_event_id": "P1_m1_n1", "end_event_id": "P1_m1_n4", "voice": "1", "staff": 1 }
      ],
      "dynamics": [
        { "measure": 1, "onset": 0, "mark": "mp", "staff": 1 }
      ],
      "hairpins": [
        { "start_measure": 1, "start_onset": 0, "end_measure": 2, "end_onset": 0, "kind": "cresc", "staff": 1 }
      ],
      "expressions": [
        { "measure": 1, "onset": 0, "text": "dolce", "above": false }
      ]
    }
  ]
}
```

4. **Validate musical invariants**
   * Run:
     `sheet2midi validate work/score.json`
   * Resolve every reported `ERROR` before continuing:
     * `BEAT_SUM`: fix missing rests, dropped notes, or wrong tuplet durations so every voice sums to the active meter.
     * `SLUR_ANCHOR` / `SLUR_ORDER`: verify slur event IDs exist and start precedes end.
     * `DYN_MEASURE` / `HAIRPIN_MEASURE` / `HAIRPIN_ORDER`: verify anchors fall within existing measures.
   * Review warnings (`RANGE`, `DOUBLE_ACC`, `TIE_ORPHAN_STOP`, `TIE_DANGLING_START`, `LARGE_LEAP`) against the original scan image.

5. **Optional round trip visual check**
   * Export clean MusicXML from any ScoreIR JSON:
     `sheet2midi export-xml work/score.json -o work/audit.musicxml`
   * If Verovio or MuseScore is installed, render SVG pages using `sheet2midi.verify.audit_render.render_audit_svg`.
   * Visually compare rendered measures back against the source scan image to catch wrong accidentals or missing bars before exporting MIDI.
