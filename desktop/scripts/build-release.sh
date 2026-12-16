#!/usr/bin/env zsh
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
target="$(rustc -vV | awk '/^host:/ { print $2 }')"
sidecar="$root/desktop/src-tauri/binaries/alphonse-daemon-$target"
signer=("$root/.venv/bin/python" "$root/desktop/scripts/macos_signing.py")
sidecar_args=("$target")
if [[ "$target" == *-apple-darwin ]]; then
  # Sign one known .app inside out. Do not create a DMG from an unsigned intermediate.
  if (( $# )) && [[ "$*" != "--bundles app" && "$*" != "--bundles=app" ]]; then
    print -u2 "The signed macOS release builds the host .app only. Use --bundles app."
    exit 2
  fi
  identity="$("${signer[@]}" preflight)"
  if [[ "${ALPHONSE_SIGNING_MODE:-local}" == developer-id ]]; then
    sidecar_args+=("$identity")
  fi
  set -- --bundles app --no-sign
fi
backup="$(mktemp -t alphonse-daemon-sidecar)"
had_sidecar=false

if [[ -f "$sidecar" ]]; then
  cp "$sidecar" "$backup"
  had_sidecar=true
fi

restore_sidecar() {
  if [[ "$had_sidecar" == true ]]; then
    cp "$backup" "$sidecar"
  else
    rm -f "$sidecar"
  fi
  rm -f "$backup"
}
trap restore_sidecar EXIT

zsh "$root/desktop/scripts/build-daemon-sidecar.sh" "${sidecar_args[@]}"
cd "$root/desktop"
"$root/desktop/node_modules/.bin/tauri" build --target "$target" "$@"
if [[ "$target" == *-apple-darwin ]]; then
  bundle="${CARGO_TARGET_DIR:-$root/desktop/src-tauri/target}/$target/release/bundle/macos/Alphonse Desktop.app"
  "${signer[@]}" sign "$bundle"
fi
