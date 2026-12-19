# voicemix

Make custom voices from recordings, blend them into new fictional voices, and turn text into speech, all from one command.
Built on [Applio](https://github.com/IAHispano/Applio) (RVC voice conversion), which the installer sets up for you.

```bash
voicemix make alice alice.mp3                       # train a voice from 20-40 min of audio
voicemix combine alice bob                          # blend voices -> new voice "alice+bob"
voicemix convert alice+bob "Hello there." out.mp3   # text to speech in any voice
voicemix generate recordings/                       # make a voice per file, then every combination
voicemix voices                                     # what's ready to use
voicemix synth narrator am_puck:0.5,am_onyx:0.5     # make a voice with no recordings at all
```

## Install

**Windows 10/11:** [download this repo as a ZIP](../../archive/refs/heads/main.zip), unzip it, and double-click **`install.bat`**.
If the repo is public, you can instead paste this into PowerShell:
```powershell
irm https://raw.githubusercontent.com/gremstard/voicemix/main/install.ps1 | iex
```

**macOS / Linux:**
```bash
git clone https://github.com/gremstard/voicemix.git && cd voicemix && ./install.sh
```

The installer sets up Git, FFmpeg, [uv](https://github.com/astral-sh/uv) (which brings its own Python 3.12), Applio and its base models, and the `voicemix` command. It needs no admin rights on Windows. Everything goes in `~/voicemix` (`%USERPROFILE%\voicemix` on Windows), or set `VOICEMIX_HOME` first to put it elsewhere. Plan for about **10 GB** for the install, plus about 1 GB per trained voice and about 55 MB per combination. Open a new terminal afterwards so `voicemix` is on your PATH. Re-running the installer updates voicemix and keeps your voices.

| Hardware | Training 30 min of audio, 150 epochs |
|---|---|
| NVIDIA GPU (Windows/Linux) | ~1-3 hours, depending on the card |
| Apple Silicon (M-series) | ~10 hours |
| CPU only | days. Not recommended |

## Commands

### `voicemix make NAME AUDIO...`
Trains a voice from one or more audio files or folders (mp3, wav, m4a, flac, ogg).
- `--epochs 150`: longer training is closer to the source but slower. 100-300 is typical.
- `--batch 8`: lower it if you run out of GPU memory.
- `--force`: start over from scratch.

It's safe to stop with **Ctrl-C**. Run the same command again and it continues where it left off.

**Good source audio:** 20-40 minutes of one speaker, with no music, background noise or other voices. Only use voices you have the right to clone.

### `voicemix combine VOICE1 VOICE2 [VOICE3...]`
Blends the voices' models into a new voice, named `VOICE1+VOICE2` unless you pass `--name`.
- `--weights 0.7,0.3`: uneven mixes often sound more natural than 50/50.
- Combined voices can be combined again.

### `voicemix convert VOICE "text" OUTPUT`
Writes speech to `OUTPUT` (`.mp3`, `.wav`, `.flac`, `.ogg`, `.m4a`).
A base voice reads the text first, then your model re-voices it. The base voice sets the rhythm and intonation, and your model sets the sound of the voice.
By default the base is **Kokoro**, a free, natural-sounding TTS that runs locally. voicemix inserts real pauses at commas and sentence ends, which is most of what makes raw TTS sound rushed. Voices made with `synth` use their own Kokoro voices as the base. Other voices get a male or female base voice chosen from their measured pitch. The pitch shift is automatic in every case.
- `--file` / `-f`: TEXT is a path to a `.txt` file.
- `--pitch N`: override the semitone shift.
- `--engine kokoro|edge|system`: Kokoro (default, local), Microsoft Edge TTS (online), or the OS's built-in voice.
- `--base-voice NAME`: choose the base voice (`voicemix base-voices`, or `--engine edge` for Edge voices). Kokoro voices can be mixed: `am_puck:0.6,am_onyx:0.4`.
- `--rate N`: speaking speed, -100 to 100.

### `voicemix synth NAME KOKORO_VOICE`
Makes a voice **without any recordings**. A Kokoro voice, or a mix like `am_puck:0.5,am_onyx:0.5`, reads a public-domain book aloud (Alice in Wonderland by default, or `--text sherlock` or your own `.txt`). voicemix then trains on that audio.
Kokoro's voices are synthetic and Apache-2.0 licensed, so the results don't imitate a real person. Combine synth voices with `combine` to get original voices.
- `--minutes 15` of generated audio, `--epochs 100`. Clean synthetic audio needs less than real recordings.
- Listen first: `voicemix base-voices` lists them (a = US, b = UK; f = female, m = male).

### `voicemix generate FOLDER`
Makes a voice from every audio file in the folder, named after the file (`Old Man.mp3` becomes `Old-Man`). A sub-folder counts as one voice made from all its files. After that it creates **every combination** of 2 or more voices.
The number of combinations grows fast: 5 voices give 26 and 10 voices give 1013. Use `--max-mix 2` for pairs only, or `--no-combine`.
Re-running skips anything already done.

### `voicemix voices`
Lists ready voices with their type, training progress and pitch. `--all` also shows voices still training or broken.

### Other
- `voicemix remove NAME...`: delete voices.
- `voicemix ui`: open Applio's web interface. It has the same voices, plus real-time conversion, audio-file conversion and TensorBoard.

## Moving to another computer
Install voicemix there, then copy the voice folders from `voicemix/applio/logs/` across. Each voice needs only its `voicemix.json`, `.index` and `NAME*.pth` files. `G_*.pth`/`D_*.pth` are only needed to continue training.

## Notes
- Kokoro's model (~350 MB) downloads on first use.
- Every voice is trained at 40 kHz with the HiFi-GAN vocoder, so any voices made with voicemix can be blended.
- Applio is pinned to a tested version in the installers (`APPLIO_COMMIT`).
- Settings: `VOICEMIX_HOME` sets the install location. `VOICEMIX_APPLIO` points voicemix at an existing Applio folder.
