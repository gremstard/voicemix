# voicemix installer for Windows 10/11 (no admin rights needed).
# Installs Git, FFmpeg, uv (which brings its own Python), Applio and the voicemix command.
#
#   Double-click install.bat
#   or in PowerShell:  irm https://raw.githubusercontent.com/gremstard/voicemix/main/install.ps1 | iex
#
# Settings (environment variables): VOICEMIX_HOME (default %USERPROFILE%\voicemix)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$RepoUrl      = if ($env:VOICEMIX_REPO) { $env:VOICEMIX_REPO } else { 'https://github.com/gremstard/voicemix.git' }
$ApplioUrl    = 'https://github.com/IAHispano/Applio.git'
$ApplioCommit = 'a8e5ad43c4c47f6251b696740bb4c1e64410a65d'   # tested version
$HomeDir      = if ($env:VOICEMIX_HOME) { $env:VOICEMIX_HOME } else { Join-Path $env:USERPROFILE 'voicemix' }
$Applio       = Join-Path $HomeDir 'applio'
$Bin          = Join-Path $HomeDir 'bin'

function Say($m) { Write-Host "==> $m" -ForegroundColor Green }
function Die($m) { Write-Host "Error: $m" -ForegroundColor Red; throw "voicemix install failed: $m" }
function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
                [Environment]::GetEnvironmentVariable('Path', 'User') + ';' +
                (Join-Path $env:USERPROFILE '.local\bin')
}
function Need($cmd) { -not (Get-Command $cmd -ErrorAction SilentlyContinue) }
function Check($what) { if ($LASTEXITCODE -ne 0) { Die "$what failed (exit code $LASTEXITCODE)" } }

if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { Die 'voicemix needs 64-bit Windows on an x64 processor.' }
New-Item -ItemType Directory -Force -Path $HomeDir, $Bin | Out-Null

# --- system tools ------------------------------------------------------------
foreach ($t in @(@{cmd='git'; id='Git.Git'}, @{cmd='ffmpeg'; id='Gyan.FFmpeg'})) {
    if (Need $t.cmd) {
        if (Need 'winget') { Die "Please install $($t.cmd) (winget is missing; get 'App Installer' from the Microsoft Store)." }
        Say "Installing $($t.cmd)"
        winget install --id $t.id -e --silent --accept-package-agreements --accept-source-agreements
        Refresh-Path
        if (Need $t.cmd) { Die "$($t.cmd) installed but isn't on PATH yet. Close this window and run the installer again." }
    }
}
if (Need 'uv') {
    Say 'Installing uv (Python manager)'
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    Refresh-Path
}

# --- Applio ------------------------------------------------------------------
if (-not (Test-Path (Join-Path $Applio 'core.py'))) {
    Say 'Downloading Applio'
    git init -q $Applio; Check 'git init'
    git -C $Applio fetch -q --depth 1 $ApplioUrl $ApplioCommit; Check 'Downloading Applio'
    git -C $Applio checkout -q FETCH_HEAD; Check 'git checkout'
}
Push-Location $Applio
$Py = Join-Path $Applio '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { Say 'Creating Python 3.12 environment'; uv venv -q .venv --python 3.12; Check 'Creating Python environment' }

$env:UV_HTTP_TIMEOUT = '300'
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Say 'Installing Applio dependencies for your NVIDIA GPU (several GB, takes a while)'
    $Index = 'https://download.pytorch.org/whl/cu128'
} else {
    Say 'No NVIDIA GPU found: installing CPU version (training will be very slow)'
    $Index = 'https://download.pytorch.org/whl/cpu'
}
uv pip install -q --python $Py python-ffmpeg -r requirements.txt --extra-index-url $Index --index-strategy unsafe-best-match
Check 'Installing Applio dependencies'

# --- voicemix ----------------------------------------------------------------
$Here = if ($PSScriptRoot) { $PSScriptRoot } else { '' }
if ($Here -and (Test-Path (Join-Path $Here 'pyproject.toml')) -and (Test-Path (Join-Path $Here 'voicemix'))) {
    $Src = $Here
} else {
    $Src = Join-Path $HomeDir 'voicemix-src'
    if (Test-Path (Join-Path $Src '.git')) { git -C $Src pull -q --ff-only } else { git clone -q $RepoUrl $Src }
    Check 'Downloading voicemix'
}
Say "Installing voicemix from $Src"
uv pip install -q --python $Py -e $Src; Check 'Installing voicemix'

Say 'Downloading base models (pitch, features, pretrained voices)'
& $Py core.py prerequisites --pretraineds-hifigan --models --exe | Out-Null; Check 'Downloading base models'

Pop-Location
$Shim = "@setlocal`r`n@set PYTHONUTF8=1`r`n@`"$Applio\.venv\Scripts\voicemix.exe`" %*`r`n"
[IO.File]::WriteAllText((Join-Path $Bin 'voicemix.cmd'), $Shim)

$UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (-not $UserPath) { $UserPath = '' }
if (($UserPath -split ';') -notcontains $Bin) {
    [Environment]::SetEnvironmentVariable('Path', ($UserPath.TrimEnd(';') + ";$Bin").TrimStart(';'), 'User')
    Say "Added $Bin to your PATH (open a new terminal to use it)"
}
$env:Path += ";$Bin"

& (Join-Path $Bin 'voicemix.cmd') --version
Say 'Done! Open a new terminal and try:  voicemix make myvoice recording.mp3'
