"""Audio helpers: ffmpeg conversion, pitch measurement, base text-to-speech."""

import asyncio
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"}

# Edge TTS base voices used when the target voice's pitch is known
BASE_LOW = "en-US-AndrewNeural"   # for voices under ~165 Hz
BASE_HIGH = "en-US-AvaNeural"     # for voices above


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        sys.exit("ffmpeg is not installed or not on PATH (the installer sets it up).")
    return exe


def to_wav(src: Path, dest: Path, sr: int = 48000):
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg(), "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), str(dest)],
        check=True,
    )


def export(src_wav: Path, dest: Path):
    """Copy/convert the final wav to whatever format dest's extension asks for."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".wav":
        shutil.copyfile(src_wav, dest)
        return
    extra = ["-b:a", "192k"] if dest.suffix.lower() in {".mp3", ".m4a", ".aac", ".ogg"} else []
    subprocess.run(
        [ffmpeg(), "-nostdin", "-loglevel", "error", "-y", "-i", str(src_wav), *extra, str(dest)],
        check=True,
    )


def duration(path: Path) -> float:
    import soundfile as sf

    return sf.info(str(path)).duration


def median_f0(paths, max_seconds: float = 90.0):
    """Median speaking pitch (Hz) over up to max_seconds of the given audio files."""
    import librosa
    import numpy as np

    voiced, used = [], 0.0
    for p in paths:
        if used >= max_seconds:
            break
        y, sr = librosa.load(str(p), sr=16000, mono=True, duration=max_seconds - used)
        used += len(y) / sr
        f0, flag, _ = librosa.pyin(y, fmin=60, fmax=600, sr=sr, frame_length=1024)
        voiced.append(f0[flag & ~np.isnan(f0)])
    allf = np.concatenate(voiced) if voiced else np.array([])
    return float(np.median(allf)) if allf.size > 50 else None


def semitones(target_hz, base_hz) -> int:
    if not target_hz or not base_hz:
        return 0
    return max(-24, min(24, round(12 * math.log2(target_hz / base_hz))))


def edge_tts(text: str, voice: str, rate: int, out_mp3: Path):
    import edge_tts as et

    rate_s = f"+{rate}%" if rate >= 0 else f"{rate}%"
    last = None
    for attempt in range(4):  # the online service occasionally drops a request
        try:
            asyncio.run(et.Communicate(text, voice, rate=rate_s).save(str(out_mp3)))
            if out_mp3.exists() and out_mp3.stat().st_size > 0:
                return
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Edge TTS failed (no internet? try --offline): {last}")


def offline_tts(text: str, out_wav: Path, tmp: Path):
    """Use the operating system's built-in voice."""
    txt = tmp / "text.txt"
    txt.write_text(text, encoding="utf-8")
    if sys.platform == "darwin":
        aiff = tmp / "base.aiff"
        subprocess.run(["say", "-o", str(aiff), "-f", str(txt)], check=True)
        to_wav(aiff, out_wav, 44100)
    elif os.name == "nt":
        q = lambda p: str(p).replace("'", "''")  # PowerShell single-quote escaping
        ps = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"$s.SetOutputToWaveFile('{q(out_wav)}');"
            f"$s.Speak([IO.File]::ReadAllText('{q(txt)}'));$s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    else:
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not exe:
            sys.exit("Offline TTS on Linux needs espeak-ng (sudo apt install espeak-ng).")
        subprocess.run([exe, "-w", str(out_wav), "-f", str(txt)], check=True)
