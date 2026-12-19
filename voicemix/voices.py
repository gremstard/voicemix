"""Voice bookkeeping: metadata, model lookup, status, blending."""

import hashlib
import json
import re
import shutil
from collections import OrderedDict
from pathlib import Path

from .applio import datasets_dir, logs_dir

META = "voicemix.json"
_WEIGHTS = re.compile(r"_(\d+)e_(\d+)s\.pth$")


def clean_name(raw: str) -> str:
    name = re.sub(r"\s+", "-", raw.strip())
    name = re.sub(r"[^A-Za-z0-9_.\-]", "", name).strip(".-")
    if not name:
        raise ValueError(f"'{raw}' does not make a usable voice name")
    return name


def combo_name(parts) -> str:
    name = "+".join(parts)
    if len(name) > 80:  # keep Windows paths short; the recipe is stored in metadata
        digest = hashlib.sha1(name.encode()).hexdigest()[:8]
        name = f"mix{len(parts)}-{digest}"
    return name


def voice_dir(name: str) -> Path:
    return logs_dir() / name


def read_meta(name: str) -> dict:
    p = voice_dir(name) / META
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return {}


def write_meta(name: str, **updates) -> dict:
    meta = read_meta(name)
    meta.update(updates)
    d = voice_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    (d / META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def model_files(name: str):
    """Return (pth, index, epoch) for the newest usable model of a voice, or (None, None, 0)."""
    d = voice_dir(name)
    if not d.is_dir():
        return None, None, 0
    best, best_epoch = None, -1
    for p in d.glob("*.pth"):
        if re.match(r"[GD]_\d+\.pth$", p.name):
            continue  # training checkpoints, not usable models
        m = _WEIGHTS.search(p.name)
        epoch = int(m.group(1)) if m else 0
        if (epoch, p.stat().st_mtime) > (best_epoch, best.stat().st_mtime if best else 0):
            best, best_epoch = p, epoch
    index = next(iter(sorted(d.glob("*.index"))), None)
    return best, index, max(best_epoch, 0)


def all_voices():
    root = logs_dir()
    if not root.is_dir():
        return []
    skip = {"mute", "mute_spin", "mute_spin-v2", "reference", "zips"}
    return sorted(
        p.name for p in root.iterdir() if p.is_dir() and p.name not in skip and not p.name.startswith(".")
    )


def status(name: str) -> dict:
    meta = read_meta(name)
    pth, index, epoch = model_files(name)
    kind = meta.get("type", "external" if pth else "unknown")
    if kind == "blend":
        state = "ready" if pth else "missing"
        detail = " + ".join(f"{k} {v:.0%}" for k, v in meta.get("parents", {}).items())
    elif kind == "trained":
        target = meta.get("epochs", 0)
        stage = meta.get("stage", "")
        if pth and epoch >= target:
            state = "ready"
        elif pth:
            state = "partial"  # usable, but training stopped early
        else:
            state = "training" if stage == "training" else (stage or "incomplete")
        detail = f"epoch {epoch}/{target}, {meta.get('minutes', '?')} min audio"
    else:
        state = "ready" if pth else "empty"
        detail = "made outside voicemix" if pth else ""
    if meta.get("median_f0"):
        detail += f", ~{meta['median_f0']:.0f} Hz"
    return {"name": name, "type": kind, "state": state, "detail": detail, "pth": pth, "index": index}


def remove_voice(name: str):
    shutil.rmtree(voice_dir(name), ignore_errors=True)
    shutil.rmtree(datasets_dir() / name, ignore_errors=True)
    shutil.rmtree(datasets_dir().parent / "synth" / name, ignore_errors=True)


def _weights(ckpt):
    if "weight" in ckpt:
        return ckpt["weight"]
    return OrderedDict((k, v) for k, v in ckpt["model"].items() if "enc_q" not in k)


def blend(new_name: str, parts: dict) -> Path:
    """Weighted average of N RVC models. parts = {voice_name: weight}."""
    import torch

    total = sum(parts.values())
    parts = {k: v / total for k, v in parts.items()}
    paths = {}
    for name in parts:
        pth, _, _ = model_files(name)
        if not pth:
            raise RuntimeError(f"Voice '{name}' has no model yet (see `voicemix voices`).")
        paths[name] = pth

    ckpts = {n: torch.load(p, map_location="cpu", weights_only=True) for n, p in paths.items()}
    srs = {str(c["sr"]).lower().replace("k", "000") for c in ckpts.values()}
    vocs = {c.get("vocoder", "HiFi-GAN") for c in ckpts.values()}
    if len(srs) > 1 or len(vocs) > 1:
        raise RuntimeError(f"Can't blend: models differ in sample rate {srs} or vocoder {vocs}.")
    ws = {n: _weights(c) for n, c in ckpts.items()}
    keys = sorted(next(iter(ws.values())).keys())
    if any(sorted(w.keys()) != keys for w in ws.values()):
        raise RuntimeError("Can't blend: model architectures differ.")

    out = OrderedDict()
    for key in next(iter(ws.values())):
        tensors = [(ws[n][key].float(), parts[n]) for n in parts]
        if key == "emb_g.weight":
            rows = min(t.shape[0] for t, _ in tensors)
            tensors = [(t[:rows], w) for t, w in tensors]
        out[key] = sum(t * w for t, w in tensors).half()

    first = next(iter(ckpts.values()))
    model = {
        "weight": out,
        "config": first["config"],
        "sr": srs.pop(),
        "f0": first["f0"],
        "version": first["version"],
        "vocoder": vocs.pop(),
        "info": "voicemix blend: " + ", ".join(f"{n}={w:.2f}" for n, w in parts.items()),
    }
    for k in ("epoch", "step", "embedder_model", "speakers_id"):
        if k in first:
            model[k] = first[k]
    model["model_name"] = new_name

    d = voice_dir(new_name)
    d.mkdir(parents=True, exist_ok=True)
    dest = d / f"{new_name}.pth"
    torch.save(model, dest)

    f0s = {n: read_meta(n).get("median_f0") for n in parts}
    f0 = sum(f0s[n] * w for n, w in parts.items()) if all(f0s.values()) else None
    # Blends of Kokoro-made voices read best with the matching blend of Kokoro voices
    kmix = {}
    for n, w in parts.items():
        km = read_meta(n).get("kokoro")
        if not km:
            kmix = None
            break
        for kv, kw in km.items():
            kmix[kv] = kmix.get(kv, 0) + kw * w
    write_meta(new_name, type="blend", parents=parts, median_f0=f0, kokoro=kmix or None)
    return dest
