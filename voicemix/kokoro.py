"""Kokoro: a small, local, natural-sounding TTS (Apache-2.0) used as a base voice
and as a source of license-clean training audio for brand-new voices."""

import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from .applio import applio_dir

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = {"kokoro-v1.0.onnx": 325_532_387, "voices-v1.0.bin": 28_214_398}

# Best-sounding defaults when picking a base voice automatically
DEFAULT_HIGH = "af_heart"
DEFAULT_LOW = "am_onyx"

LANGS = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "p": "pt-br",
         "j": "ja", "z": "cmn"}

# Public-domain books (Project Gutenberg) that Kokoro reads aloud to make training audio
CORPUS = {
    "alice": "https://www.gutenberg.org/cache/epub/11/pg11.txt",
    "sherlock": "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
}

_engine = None


def model_dir() -> Path:
    return applio_dir() / "rvc" / "models" / "kokoro"


def _download(url: str, dest: Path, size: int = 0):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name}{f' ({size / 1e6:.0f} MB)' if size else ''}...", file=sys.stderr)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "voicemix"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except OSError as e:
        # Python's own certificate store can reject networks that the OS trusts
        # (company proxies, antivirus HTTPS scanning); curl uses the OS store.
        curl = shutil.which("curl")
        if not curl or subprocess.run([curl, "-fsSL", "-o", str(tmp), url]).returncode != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Couldn't download {url}: {e}") from e
    tmp.replace(dest)


def engine():
    global _engine
    if _engine is None:
        from kokoro_onnx import Kokoro

        d = model_dir()
        for name, size in FILES.items():
            p = d / name
            if not p.exists() or p.stat().st_size != size:
                _download(RELEASE + name, p, size)
        _engine = Kokoro(str(d / "kokoro-v1.0.onnx"), str(d / "voices-v1.0.bin"))
    return _engine


def voices():
    return sorted(engine().get_voices())


def mix_spec(mix: dict) -> str:
    return ",".join(f"{v}:{w:.3f}" for v, w in mix.items())


def parse_mix(spec: str) -> dict:
    """'af_heart' or 'af_bella:0.6,af_nicole:0.4' -> {voice: weight} (normalised)."""
    parts = {}
    for item in spec.split(","):
        name, _, w = item.strip().partition(":")
        parts[name] = float(w) if w else 1.0
    known = set(voices())
    bad = [n for n in parts if n not in known]
    if bad:
        raise RuntimeError(f"Unknown Kokoro voice(s): {', '.join(bad)}. See `voicemix base-voices --engine kokoro`.")
    total = sum(parts.values())
    return {n: w / total for n, w in parts.items()}


def style(spec: str):
    mix = parse_mix(spec)
    k = engine()
    return sum(k.get_voice_style(n) * w for n, w in mix.items()), LANGS.get(next(iter(mix))[0], "en-us")


# Silence (seconds) after each kind of punctuation. Kokoro on its own barely pauses,
# which is a big part of why raw TTS sounds rushed and robotic.
PAUSES = [("...", 0.65), ("\u2026", 0.65), ("?", 0.55), ("!", 0.5), (".", 0.5), (";", 0.35),
          (":", 0.35), ("\u2014", 0.3), (" -", 0.3), (",", 0.24)]
_PIECE = re.compile(r"\S.*?(?:(?:\.\.\.|[.!?\u2026,;:\u2014])+[\"'\u201d\u2019)\]]*(?=\s|$)|\s-(?=\s)|$)", re.S)
_ABBREV = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Mt|vs|etc|e\.g|i\.e|No)\.$", re.I)
DEFAULT_SPEED = 0.92


def pieces(text: str):
    """Split text into clauses, each paired with the pause that should follow it."""
    out, buf = [], ""
    for m in _PIECE.finditer(" ".join(text.split())):
        chunk = f"{buf} {m.group(0).strip()}".strip()
        if _ABBREV.search(chunk):
            buf = chunk
            continue
        buf = ""
        tail = chunk.rstrip("\"'\u201d\u2019)]")
        pause = next((sec for mark, sec in PAUSES if tail.endswith(mark.strip()) and mark.strip()), 0.12)
        out.append((chunk, pause))
    if buf:
        out.append((buf, 0.3))
    return out


def speak(text: str, spec: str, out_wav: Path, speed: float = DEFAULT_SPEED):
    import numpy as np
    import soundfile as sf

    vec, lang = style(spec)
    k = engine()
    speed = max(0.5, min(2.0, speed))
    audio, sr = [], 24000
    for chunk, pause in pieces(text):
        if not re.search(r"\w", chunk):
            continue
        samples, sr = k.create(chunk, voice=vec, speed=speed, lang=lang, trim=True)
        audio += [samples, np.zeros(int(sr * pause), dtype=samples.dtype)]
    if not audio:
        raise RuntimeError("Nothing to say")
    sf.write(str(out_wav), np.concatenate(audio), sr)


def corpus_paragraphs(name_or_path: str):
    """Paragraphs of readable prose from a bundled public-domain book or a .txt file."""
    p = Path(name_or_path).expanduser()
    if p.is_file():
        text = p.read_text(encoding="utf-8", errors="replace")
    else:
        if name_or_path not in CORPUS:
            raise RuntimeError(f"Unknown text '{name_or_path}': use a .txt file or one of {', '.join(CORPUS)}")
        cache = model_dir() / f"corpus-{name_or_path}.txt"
        if not cache.exists():
            _download(CORPUS[name_or_path], cache)
        text = cache.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", text, re.S)
        text = m.group(1) if m else text
    paras = []
    for block in re.split(r"\n\s*\n", text):
        para = " ".join(block.split())
        # skip headings, tables of contents and other non-sentences
        if len(para) > 60 and re.search(r"[.!?\"']$", para) and not para.isupper():
            paras.append(para.replace("_", ""))
    return paras
