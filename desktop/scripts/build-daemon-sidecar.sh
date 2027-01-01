#!/usr/bin/env zsh
set -euo pipefail

# Builds the standalone daemon executable expected by Tauri's externalBin
# setting. The current Rust host target is used unless one is supplied.
target="${1:-$(rustc -vV | awk '/^host:/ { print $2 }')}"
if [[ -z "$target" ]]; then
  print -u2 "could not determine Rust target triple"
  exit 1
fi
root="$(cd "$(dirname "$0")/../.." && pwd)"
output="$root/desktop/src-tauri/binaries/alphonse-daemon-$target"
python_bin="$root/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  python_bin="python"
fi

cd "$root"
# Developer ID releases need the embedded native libraries signed by the same team.
signing=()
if [[ -n "${2:-}" ]]; then
  signing=(--codesign-identity "$2")
fi
# Cache and verify only the public tokenizer data during the build.
vocab_dir="$(mktemp -d)"
trap 'rm -rf "$vocab_dir"' EXIT
TIKTOKEN_CACHE_DIR="$vocab_dir" "$python_bin" -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'
# dateparser imports the configured languages dynamically. Check both languages
# and the native number parser before freezing the daemon.
"$python_bin" -c 'import dateparser.data.date_translation_data.en, dateparser.data.date_translation_data.es, text_to_num'
"$python_bin" -m PyInstaller --onefile "${signing[@]}" --collect-submodules tiktoken_ext --add-data "${vocab_dir}:tokenizer" --paths "$root" --collect-data alphonse.agent_v2 \
  --hidden-import dateparser.data.date_translation_data.en --hidden-import dateparser.data.date_translation_data.es \
  --name "alphonse-daemon-$target" --distpath "$(dirname "$output")" \
  --workpath /tmp/alphonse-desktop-pyinstaller --specpath /tmp \
  desktop/scripts/daemon_sidecar_entry.py
