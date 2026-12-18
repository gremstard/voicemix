"""Locating Applio and running its core.py commands."""

import os
import re
import subprocess
import sys
from pathlib import Path

SAMPLE_RATE = 40000  # every voice uses the same rate + vocoder so any two can be blended
VOCODER = "HiFi-GAN"


def applio_dir() -> Path:
    env = os.environ.get("VOICEMIX_APPLIO")
    if env:
        return Path(env).resolve()
    # Normal install: voicemix lives inside Applio's own venv (<applio>/.venv)
    guess = Path(sys.prefix).resolve().parent
    if (guess / "core.py").exists():
        return guess
    home = Path(os.environ.get("VOICEMIX_HOME", Path.home() / "voicemix"))
    return home / "applio"


def logs_dir() -> Path:
    env = os.environ.get("APPLIO_LOGS_DIR")
    return Path(env).resolve() if env else applio_dir() / "logs"


def datasets_dir() -> Path:
    return applio_dir() / "assets" / "datasets"


def check_installed():
    a = applio_dir()
    if not (a / "core.py").exists():
        sys.exit(
            f"Applio not found at {a}.\n"
            "Run the voicemix installer, or set VOICEMIX_APPLIO to your Applio folder."
        )


def _env():
    env = os.environ.copy()
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    env.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def gpu_arg() -> str:
    import torch

    if torch.cuda.is_available() or torch.backends.mps.is_available():
        return "0"
    return "-"


def device_name() -> str:
    import torch

    if torch.cuda.is_available():
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    if torch.backends.mps.is_available():
        return "Apple GPU (MPS)"
    return "CPU (slow)"


_FAIL = re.compile(r"\bfailed\b|Traceback \(most recent call last\)", re.I)


def run_core(*args, quiet=False) -> str:
    """Run `python core.py <args>` inside Applio, streaming output.

    Applio's CLI often exits 0 even when a step fails, so we also scan the output.
    """
    cmd = [sys.executable, str(applio_dir() / "core.py"), *map(str, args)]
    proc = subprocess.Popen(
        cmd,
        cwd=applio_dir(),
        env=_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    tail = bytearray()
    try:
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(1)
            if not chunk:
                break
            if not quiet:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            tail += chunk
            del tail[:-20000]
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        raise
    text = tail.decode("utf-8", "replace")
    last_lines = "\n".join(text.strip().splitlines()[-3:])
    if proc.returncode != 0 or _FAIL.search(last_lines):
        if quiet:
            sys.stderr.write(text[-4000:] + "\n")
        raise RuntimeError(f"Applio step failed: {args[0]}\n{last_lines}")
    return text
