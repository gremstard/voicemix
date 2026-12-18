#!/usr/bin/env bash
# voicemix installer for macOS and Linux.
# Installs ffmpeg, uv (which brings its own Python), Applio, and the voicemix command.
#
#   curl -LsSf https://raw.githubusercontent.com/gremstard/voicemix/main/install.sh | bash
#   or, from a downloaded copy:  ./install.sh
#
# Settings (environment variables):
#   VOICEMIX_HOME      where everything goes (default: ~/voicemix)
#   VOICEMIX_NO_PATH=1 don't add voicemix to your shell's PATH
set -euo pipefail

REPO_URL="${VOICEMIX_REPO:-https://github.com/gremstard/voicemix.git}"
APPLIO_URL="https://github.com/IAHispano/Applio.git"
APPLIO_COMMIT="a8e5ad43c4c47f6251b696740bb4c1e64410a65d"   # tested version
HOME_DIR="${VOICEMIX_HOME:-$HOME/voicemix}"
APPLIO="$HOME_DIR/applio"
BIN="$HOME_DIR/bin"

SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; fi

say() { printf '\033[1;32m==> %s\033[0m\n' "$*"; }
die() { printf '\033[1;31mError: %s\033[0m\n' "$*" >&2; exit 1; }

mkdir -p "$HOME_DIR" "$BIN"

# --- system tools -----------------------------------------------------------
if ! command -v git >/dev/null || ! command -v ffmpeg >/dev/null; then
  say "Installing git and ffmpeg"
  if [[ "$(uname)" == "Darwin" ]]; then
    command -v brew >/dev/null || die "Homebrew is required on macOS: https://brew.sh"
    brew install git ffmpeg
  elif command -v apt-get >/dev/null; then sudo apt-get update && sudo apt-get install -y git ffmpeg build-essential
  elif command -v dnf >/dev/null; then sudo dnf install -y git ffmpeg-free gcc gcc-c++
  elif command -v pacman >/dev/null; then sudo pacman -Sy --noconfirm git ffmpeg base-devel
  else die "Please install git and ffmpeg, then re-run."; fi
fi
if ! command -v uv >/dev/null; then
  say "Installing uv (Python manager)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# --- Applio -----------------------------------------------------------------
if [[ ! -f "$APPLIO/core.py" ]]; then
  say "Downloading Applio"
  git init -q "$APPLIO"
  git -C "$APPLIO" fetch -q --depth 1 "$APPLIO_URL" "$APPLIO_COMMIT"
  git -C "$APPLIO" checkout -q FETCH_HEAD
fi
cd "$APPLIO"
[[ -x .venv/bin/python ]] || { say "Creating Python 3.12 environment"; uv venv -q .venv --python 3.12; }
PY="$APPLIO/.venv/bin/python"

say "Installing Applio dependencies (a few GB, first time takes a while)"
export UV_HTTP_TIMEOUT=300
if [[ "$(uname)" == "Darwin" ]]; then
  uv pip install -q --python "$PY" python-ffmpeg -r requirements.txt
elif command -v nvidia-smi >/dev/null; then
  uv pip install -q --python "$PY" python-ffmpeg -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
else
  uv pip install -q --python "$PY" python-ffmpeg -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
fi

# --- voicemix ---------------------------------------------------------------
if [[ -n "$SCRIPT_DIR" && -f "$SCRIPT_DIR/pyproject.toml" && -d "$SCRIPT_DIR/voicemix" ]]; then
  SRC="$SCRIPT_DIR"                       # running from a checkout
else
  SRC="$HOME_DIR/voicemix-src"
  if [[ -d "$SRC/.git" ]]; then git -C "$SRC" pull -q --ff-only; else git clone -q "$REPO_URL" "$SRC"; fi
fi
say "Installing voicemix from $SRC"
uv pip install -q --python "$PY" -e "$SRC"

say "Downloading base models (pitch, features, pretrained voices)"
"$PY" core.py prerequisites --pretraineds-hifigan --models --exe >/dev/null

cat > "$BIN/voicemix" <<EOF
#!/bin/sh
exec "$APPLIO/.venv/bin/voicemix" "\$@"
EOF
chmod +x "$BIN/voicemix"

if [[ "${VOICEMIX_NO_PATH:-}" != 1 ]] && [[ ":$PATH:" != *":$BIN:"* ]]; then
  rcs=()
  for rc in "$HOME/.zshrc" "$HOME/.bashrc"; do if [[ -f "$rc" ]]; then rcs+=("$rc"); fi; done
  (( ${#rcs[@]} )) || rcs=("$HOME/.$(basename "${SHELL:-bash}")rc")
  for rc in "${rcs[@]}"; do
    grep -qs "$BIN" "$rc" || printf '\nexport PATH="%s:$PATH"  # voicemix\n' "$BIN" >> "$rc"
  done
  say "Added $BIN to your PATH (open a new terminal to use it)"
fi

"$BIN/voicemix" --version
say "Done! Try:  voicemix make myvoice recording.mp3"
