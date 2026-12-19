"""voicemix: make, combine and speak with custom voices (powered by Applio)."""

import itertools
import os
import sys
import tempfile
from pathlib import Path

import click

from . import __version__
from .applio import SAMPLE_RATE, VOCODER, applio_dir, check_installed, datasets_dir, device_name, gpu_arg, run_core
from .audio import AUDIO_EXTS, BASE_HIGH, BASE_LOW, duration, edge_tts, export, median_f0, offline_tts, semitones, to_wav
from . import kokoro
from .voices import (
    all_voices,
    blend,
    clean_name,
    combo_name,
    model_files,
    read_meta,
    remove_voice,
    status,
    write_meta,
)

STAGES = ["converted", "preprocessed", "extracted", "training", "done"]


def _past(meta, stage):
    have = meta.get("stage")
    return have in STAGES and STAGES.index(have) >= STAGES.index(stage)


def _collect_audio(sources):
    files = []
    for s in sources:
        p = Path(s).expanduser()
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXTS)
        elif p.is_file():
            files.append(p)
        else:
            raise click.BadParameter(f"{s} not found")
    if not files:
        raise click.BadParameter("no audio files found")
    return files


def make_voice(name, files, epochs, batch, force=False):
    """Train one voice. Resumes any step that already finished."""
    name = clean_name(name)
    if force:
        remove_voice(name)
    st = status(name)
    meta = read_meta(name)
    if st["state"] == "ready" and meta.get("type") == "trained" and meta.get("epochs", 0) >= epochs:
        click.secho(f"✓ {name} is already made (use --force to retrain).", fg="green")
        return True
    if meta.get("type") == "blend":
        raise click.ClickException(f"'{name}' is a combined voice; pick another name.")

    click.secho(f"\n=== Making voice '{name}' on {device_name()} ===", bold=True)
    ds = datasets_dir() / name
    write_meta(name, type="trained", epochs=epochs, sources=[str(f) for f in files])

    if not _past(meta, "converted"):
        click.echo(f"[1/4] Converting {len(files)} file(s)")
        ds.mkdir(parents=True, exist_ok=True)
        for f in files:
            to_wav(f, ds / f"{clean_name(f.stem)}.wav")
        wavs = sorted(ds.glob("*.wav"))
        minutes = sum(duration(w) for w in wavs) / 60
        click.echo(f"      {minutes:.1f} minutes of audio")
        if minutes < 5:
            click.secho("      Warning: under 5 minutes; expect a rough model (20-40 min is ideal).", fg="yellow")
        f0 = median_f0(wavs)
        meta = write_meta(name, stage="converted", minutes=round(minutes, 1), median_f0=f0)

    cores = max(1, (os.cpu_count() or 2) - 1)
    if not _past(meta, "preprocessed"):
        click.echo("[2/4] Slicing and cleaning audio")
        run_core("preprocess", "--model-name", name, "--dataset-path", ds, "--sample-rate", SAMPLE_RATE,
                 "--cpu-cores", min(cores, 64), "--cut-preprocess", "Automatic", "--process-effects", quiet=True)
        meta = write_meta(name, stage="preprocessed")

    if not _past(meta, "extracted"):
        click.echo("[3/4] Extracting pitch and voice features")
        run_core("extract", "--model-name", name, "--f0-method", "rmvpe", "--gpu", gpu_arg(),
                 "--cpu-cores", min(cores, 64), "--sample-rate", SAMPLE_RATE, "--embedder-model", "contentvec",
                 quiet=True)
        meta = write_meta(name, stage="extracted")

    click.echo(f"[4/4] Training {epochs} epochs (Ctrl-C is safe; run the same command again to resume)")
    write_meta(name, stage="training")
    save_every = max(1, min(25, epochs))
    run_core("train", "--model-name", name, "--vocoder", VOCODER, "--sample-rate", SAMPLE_RATE,
             "--total-epoch", epochs, "--save-every-epoch", save_every, "--save-only-latest",
             "--batch-size", batch, "--gpu", gpu_arg(), "--pretrained", "--index-algorithm", "Auto")
    write_meta(name, stage="done")
    click.secho(f"✓ Voice '{name}' is ready.", fg="green")
    return True


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="voicemix")
def cli():
    """Make custom voices from recordings, combine them, and turn text into speech."""
    check_installed()


@cli.command()
@click.argument("name")
@click.argument("audio", nargs=-1, required=True)
@click.option("--epochs", default=150, show_default=True, help="Training length. More = closer match, slower.")
@click.option("--batch", default=8, show_default=True, help="Lower it if you run out of GPU memory.")
@click.option("--force", is_flag=True, help="Throw away any previous attempt and start over.")
def make(name, audio, epochs, batch, force):
    """Train a voice NAME from audio files or folders (20-40 min of one speaker)."""
    make_voice(name, _collect_audio(audio), epochs, batch, force)


@cli.command()
@click.argument("voices", nargs=-1, required=True)
@click.option("--name", "-n", help="Name for the new voice (default: A+B).")
@click.option("--weights", "-w", help="Comma-separated mix, e.g. 0.7,0.3 (default: equal).")
def combine(voices, name, weights):
    """Blend two or more voices into a new one."""
    if len(voices) < 2:
        raise click.UsageError("give at least two voices")
    if weights:
        ws = [float(x) for x in weights.split(",")]
        if len(ws) != len(voices):
            raise click.UsageError("need one weight per voice")
    else:
        ws = [1.0] * len(voices)
    name = clean_name(name) if name else combo_name(voices)
    dest = blend(name, dict(zip(voices, ws)))
    click.secho(f"✓ Combined voice '{name}' -> {dest}", fg="green")


@cli.command()
@click.argument("voice")
@click.argument("text")
@click.argument("output", type=click.Path(dir_okay=False))
@click.option("--file", "-f", "from_file", is_flag=True, help="Treat TEXT as a path to a .txt file.")
@click.option("--engine", "-e", type=click.Choice(["kokoro", "edge", "system"]), default="kokoro", show_default=True,
              help="Base TTS: kokoro (local, natural), edge (Microsoft, online), system (OS voice).")
@click.option("--base-voice", "-b", help="Base voice that reads the text first (see `voicemix base-voices`). "
                                         "Kokoro voices can be mixed: af_bella:0.6,af_sky:0.4")
@click.option("--pitch", "-p", type=int, help="Semitone shift. Default: automatic from the voice's pitch.")
@click.option("--rate", "-r", default=0, help="Speaking speed, -100..100.")
@click.option("--index-rate", default=0.3, show_default=True, help="0-1, how strongly to use the voice's index.")
@click.option("--offline", is_flag=True, hidden=True, help="Same as --engine system.")
def convert(voice, text, output, from_file, engine, base_voice, pitch, rate, index_rate, offline):
    """Speak TEXT in VOICE and save it to OUTPUT (.mp3, .wav, .flac, .ogg, .m4a)."""
    if offline:
        engine = "system"
    st = status(voice)
    if not st["pth"]:
        raise click.ClickException(f"Voice '{voice}' isn't ready. See `voicemix voices`.")
    if st["state"] == "partial":
        click.secho("Note: this voice's training didn't finish; using the latest save.", fg="yellow")
    if from_file:
        text = Path(text).expanduser().read_text(encoding="utf-8")
    if not text.strip():
        raise click.UsageError("no text to speak")
    target_f0 = read_meta(voice).get("median_f0")
    high = (target_f0 or 0) > 165
    out = Path(output).expanduser().resolve()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        base_wav = tmp / "base.wav"
        if engine == "system":
            base_voice = "system voice"
            offline_tts(text, base_wav, tmp)
        elif engine == "kokoro":
            own = read_meta(voice).get("kokoro")
            base_voice = base_voice or (kokoro.mix_spec(own) if own else None) or (
                kokoro.DEFAULT_HIGH if high else kokoro.DEFAULT_LOW)
            kokoro.speak(text, base_voice, base_wav, speed=kokoro.DEFAULT_SPEED * (1 + rate / 100))
        else:
            base_voice = base_voice or (BASE_HIGH if high else BASE_LOW)
            mp3 = tmp / "base.mp3"
            edge_tts(text, base_voice, rate, mp3)
            to_wav(mp3, base_wav, 44100)
        if pitch is None:
            pitch = semitones(target_f0, median_f0([base_wav], 60)) if target_f0 else 0
        click.echo(f"Speaking as {voice} (base {base_voice}, pitch {pitch:+d})")
        rvc_wav = tmp / "voiced.wav"
        index = st["index"]
        run_core("infer", "--input-path", base_wav, "--output-path", rvc_wav, "--pth-path", st["pth"],
                 "--index-path", index or "", "--index-rate", index_rate if index else 0,
                 "--pitch", pitch, "--export-format", "WAV", quiet=True)
        export(rvc_wav, out)
    click.secho(f"✓ Saved {out}", fg="green")


@cli.command()
@click.argument("name")
@click.argument("kokoro_voice")
@click.option("--minutes", default=15, show_default=True, help="How much training audio to generate.")
@click.option("--text", "text_source", default="alice", show_default=True,
              help=f"What Kokoro reads: {', '.join(kokoro.CORPUS)} (public-domain books) or a .txt file.")
@click.option("--epochs", default=100, show_default=True)
@click.option("--batch", default=8, show_default=True)
def synth(name, kokoro_voice, minutes, text_source, epochs, batch):
    """Make a voice NAME from a Kokoro voice, with no recordings needed.

    KOKORO_VOICE is one voice (am_michael) or a mix (am_michael:0.6,bm_george:0.4).
    Kokoro's voices are synthetic and Apache-licensed, so the results are yours to use.
    """
    import soundfile as sf

    name = clean_name(name)
    mix = kokoro.parse_mix(kokoro_voice)
    stage = applio_dir() / "assets" / "synth" / name
    stage.mkdir(parents=True, exist_ok=True)
    have = sum(duration(w) for w in stage.glob("*.wav")) / 60
    if have < minutes:
        click.echo(f"Generating {minutes - have:.0f} min of '{kokoro_voice}' reading '{text_source}'")
        paras = kokoro.corpus_paragraphs(text_source)
        chunks, cur = [], ""
        for para in paras:  # ~1-minute chunks
            cur = f"{cur} {para}".strip()
            if len(cur) > 850:
                chunks.append(cur)
                cur = ""
        n = len(list(stage.glob("*.wav")))
        if n >= len(chunks):
            raise click.ClickException("Ran out of text; pass a longer --text file.")
        with click.progressbar(length=int((minutes - have) * 60), label="  speaking") as bar:
            for i in range(n, len(chunks)):
                if have >= minutes:
                    break
                out = stage / f"{i:04d}.wav"
                kokoro.speak(chunks[i], kokoro_voice, out.with_suffix(".tmp.wav"))
                out.with_suffix(".tmp.wav").replace(out)
                secs = sf.info(str(out)).duration
                have += secs / 60
                bar.update(int(secs))
    write_meta(name, kokoro=mix, text=text_source)
    make_voice(name, sorted(stage.glob("[0-9]*.wav")), epochs, batch)


@cli.command()
@click.argument("folder", type=click.Path(exists=True, file_okay=False))
@click.option("--epochs", default=150, show_default=True)
@click.option("--batch", default=8, show_default=True)
@click.option("--max-mix", type=int, help="Largest group to combine (default: all of them).")
@click.option("--no-combine", is_flag=True, help="Only make the voices, skip combinations.")
@click.option("--yes", "-y", is_flag=True, help="Don't ask before creating many combinations.")
def generate(folder, epochs, batch, max_mix, no_combine, yes):
    """Make a voice from every audio file in FOLDER (named after the file), then combine every group of them.

    A sub-folder counts as one voice too, so a speaker can have several files.
    """
    folder = Path(folder)
    sources = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            sources.setdefault(clean_name(p.stem), []).append(p)
        elif p.is_dir():
            files = [f for f in sorted(p.iterdir()) if f.suffix.lower() in AUDIO_EXTS]
            if files:
                sources.setdefault(clean_name(p.name), []).extend(files)
    if not sources:
        raise click.ClickException(f"No audio files in {folder}")
    click.echo(f"Found {len(sources)} voice(s): {', '.join(sources)}")

    made, failed = [], []
    for name, files in sources.items():
        try:
            make_voice(name, files, epochs, batch)
            made.append(name)
        except (RuntimeError, OSError) as e:
            click.secho(f"✗ {name} failed: {e}", fg="red")
            failed.append(name)

    if not no_combine and len(made) >= 2:
        top = min(max_mix or len(made), len(made))
        groups = [g for k in range(2, top + 1) for g in itertools.combinations(made, k)]
        click.echo(f"\n{len(groups)} combination(s) of {len(made)} voices (~55 MB each).")
        if len(groups) > 50 and not yes:
            click.confirm(f"That's about {len(groups) * 55 / 1024:.1f} GB. Continue? (or use --max-mix 2)", abort=True)
        for g in groups:
            name = combo_name(g)
            if status(name)["state"] == "ready":
                continue
            blend(name, {v: 1.0 for v in g})
            click.echo(f"  + {name}")

    click.secho(f"\nDone: {len(made)} voice(s) made" + (f", {len(failed)} failed: {', '.join(failed)}" if failed else ""),
                fg="red" if failed else "green")
    if failed:
        sys.exit(1)


@cli.command(name="voices")
@click.option("--all", "show_all", is_flag=True, help="Also show voices that aren't usable yet.")
def voices_cmd(show_all):
    """List your voices and whether they're ready to use."""
    rows = [status(v) for v in all_voices()]
    if not show_all:
        hidden = [r for r in rows if r["state"] not in ("ready", "partial")]
        rows = [r for r in rows if r["state"] in ("ready", "partial")]
    if not rows:
        click.echo("No voices yet. Make one with: voicemix make <name> <audio.mp3>")
    else:
        w = max(len(r["name"]) for r in rows)
        colors = {"ready": "green", "partial": "yellow"}
        for r in rows:
            click.echo(f"{r['name']:<{w}}  ", nl=False)
            click.secho(f"{r['state']:<9}", fg=colors.get(r["state"], "red"), nl=False)
            click.echo(f" {r['type']:<8} {r['detail']}")
    if not show_all and hidden:
        click.echo(f"({len(hidden)} more in progress or incomplete; see --all)")


@cli.command()
@click.argument("voices", nargs=-1, required=True)
@click.option("--yes", "-y", is_flag=True, help="Don't ask for confirmation.")
def remove(voices, yes):
    """Delete voices (their models and training data)."""
    known = set(all_voices())
    missing = [v for v in voices if v not in known]
    if missing:
        raise click.ClickException(f"No such voice: {', '.join(missing)}")
    if not yes:
        click.confirm(f"Permanently delete {', '.join(voices)}?", abort=True)
    for v in voices:
        remove_voice(v)
        click.echo(f"Removed {v}")


@cli.command(name="base-voices")
@click.argument("filter_text", required=False, default="")
@click.option("--engine", "-e", type=click.Choice(["kokoro", "edge"]), default="kokoro", show_default=True)
def base_voices(filter_text, engine):
    """List base voices for `convert --base-voice` and `synth` (optionally filtered)."""
    if engine == "kokoro":
        click.echo("Kokoro voice names: first letter = language (a US, b UK, e es, f fr, h hi, i it, j ja, p pt, z zh),")
        click.echo("second = f female / m male. Mix them like am_adam:0.5,bm_lewis:0.5\n")
        for v in kokoro.voices():
            if filter_text.lower() in v:
                click.echo(v)
        return
    import asyncio

    import edge_tts

    for v in sorted(asyncio.run(edge_tts.list_voices()), key=lambda v: v["ShortName"]):
        if (filter_text or "en-").lower() in v["ShortName"].lower():
            click.echo(f"{v['ShortName']:<32} {v['Gender']}")


@cli.command()
def ui():
    """Open the Applio web interface."""
    import subprocess

    from .applio import _env

    subprocess.run([sys.executable, "app.py", "--open"], cwd=applio_dir(), env=_env())


def main():
    try:
        cli()
    except RuntimeError as e:
        click.secho(f"Error: {e}", fg="red", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nStopped. Run the same command again to pick up where it left off.")
        sys.exit(130)
