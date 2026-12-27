"""Optional WAV preview rendering via FluidSynth."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Union

_DEFAULT_SOUNDFONTS: tuple[str, ...] = (
    "/opt/homebrew/share/soundfonts/default.sf2",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/default-GM.sf2",
)


def render_wav_preview(
    midi_path: Union[str, Path],
    wav_path: Union[str, Path],
    soundfont: Union[str, Path, None] = None,
    sample_rate: int = 44100,
) -> Path:
    """Render a MIDI file to WAV using FluidSynth if installed."""
    exe = shutil.which("fluidsynth")
    if not exe:
        raise RuntimeError(
            "FluidSynth is not installed. Install it via Homebrew (brew install fluid-synth) "
            "and provide a GM SoundFont (.sf2)."
        )

    sf_path: Path | None = Path(soundfont) if soundfont else None
    if sf_path is None:
        for candidate in _DEFAULT_SOUNDFONTS:
            p = Path(candidate)
            if p.exists():
                sf_path = p
                break
    if sf_path is None or not sf_path.exists():
        raise RuntimeError(
            "No SoundFont (.sf2) found. Pass --soundfont /path/to/FluidR3_GM.sf2."
        )

    dest = Path(wav_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        exe,
        "-ni",
        "-F", str(dest),
        "-r", str(sample_rate),
        str(sf_path),
        str(midi_path),
    ]
    subprocess.run(cmd, check=True)
    return dest
