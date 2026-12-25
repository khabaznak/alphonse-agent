# Signing Alphonse Desktop on macOS

Alphonse has two executable identities. Desktop uses `local.alphonse.desktop`
and its bundled daemon uses `local.alphonse.desktop.daemon`. Both must stay
recognizable through an update. A stable identifier by itself is insufficient.
macOS uses the code's [designated requirement](https://developer.apple.com/documentation/technotes/tn3127-inside-code-signing-requirements/)
to decide whether an existing grant applies.

## Free local releases

Run the [one-time setup](../desktop/README.md#release-sidecar) on the build Mac.
The setup generates a self-signed, code-signing-only certificate with a ten-year
validity period and imports the private key as non-exportable into the user's
login Keychain. The key import allows the system codesign tool to use it.
Keychain may still ask for consent when signing. Protect access to this Mac and
only sign builds you trust. Anyone able to use this key to sign matching code
may inherit permissions granted to it.

The public SHA-1 fingerprint in
`~/Library/Application Support/Alphonse/Signing/local.sha1` selects the exact
certificate for codesign. The certificate uses RSA and SHA-256. The local
certificate is intentionally self-signed. Seeing `CSSMERR_TP_NOT_TRUSTED`
for it in `security find-identity` is expected. Do not change root trust or
grant Full Disk Access to make signing work. This identity is for this Mac.
It does not establish an Apple Team ID or authorize the protected worker.

For subsequent releases run these commands from the repository root.

```bash
(cd desktop && npm run tauri:build -- --bundles app)
target=$(rustc -vV | awk '/^host:/ { print $2 }')
app="$PWD/desktop/src-tauri/target/$target/release/bundle/macos/Alphonse Desktop.app"
.venv/bin/python desktop/scripts/macos_signing.py verify "$app"
ALPHONSE_MACOS_APP_BUNDLE="$app" .venv/bin/python -m pytest -q tests/test_macos_bundled_daemon.py
```

Use the final verified bundle only after the build succeeds. Tauri's intermediate
bundle has not passed the release checks. The build does not install the app,
restart the daemon or upload anything to Apple.

## Update and permission checks

Before replacing an installation signed with this identity, compare the actual
installed version with the candidate. This checks both executables in both
directions. A failed comparison means consent continuity is unverified.

```bash
.venv/bin/python desktop/scripts/macos_signing.py check-update \
  "$HOME/Applications/Alphonse Desktop.app" "$app"
```

The first migration from an ad hoc build is expected to fail this comparison.
Schedule that migration while someone can answer prompts. Retain the old app
and a consistent backup of its database. Wait for active work to finish, update
the app in place and restart both the daemon and Desktop. A running daemon
can continue serving old code after the app on disk has changed.

For a real permission check, use the same macOS account, installation path,
workspace and daemon launch method before and after the update.

1. On the first locally signed release, exercise an authorized read of a known
   workspace file inside Documents. Approve Documents access if intended.
   Confirm the read succeeds and inspect Privacy & Security → Files & Folders.
2. Build a changed release with the same identity and run the comparison above.
   Restart both processes on that release and repeat the same read. Confirm
   the result and record whether macOS prompted again. Check other required
   services individually. Avoid probing unrelated folders.
3. Before relying on unattended work, verify its required resources while
   someone is present. An app signature alone cannot show that access was
   granted or that an overnight task ran. A database-only read may never
   exercise Documents access.

If the pin is lost, recover the fingerprint from a known-good signed copy
with `codesign -d -r- "/path/to/Alphonse Desktop.app"`. Match the certificate
leaf hash to the Alphonse Local Release identity in the login Keychain using
`security find-identity -p codesigning`. Restore only that verified fingerprint
in uppercase. Use `preflight` to check it. Recreating a lost or expired key
changes identity and may require fresh grants. Setup refuses silent rotation.

## Local network access for a per-user LaunchAgent

On macOS 15 and later, a per-user LaunchAgent needs Local Network consent
for operations such as sending or receiving multicast. The bundled executable's
name, `alphonse-daemon`, does not make it a system LaunchDaemon. Apple
[TN3179](https://developer.apple.com/documentation/technotes/tn3179-understanding-local-network-privacy#macOS-considerations)
explains how macOS attributes helper processes to the responsible app. Apple
recommends an Apple-issued signing identity for reliable tracking. A local
certificate can pass the update checks above without proving consent continuity.

Desktop provides `NSLocalNetworkUsageDescription` in its Info.plist. The
release checks require that string in the candidate. The previous version
may lack it. Raw UDP multicast on macOS needs no iOS multicast entitlement.

For a legacy per-user job that starts the bundled sidecar directly, associate
the job with `local.alphonse.desktop` using `AssociatedBundleIdentifiers`.
Skip this step when Desktop starts its own child directly. After updating the
signed app at the path already named in the LaunchAgent, stage a private copy
using the same signing mode as the release.

```bash
app="$HOME/Applications/Alphonse Desktop.app"
agent="$HOME/Library/LaunchAgents/local.alphonse.daemon.plist"
stage=$(mktemp -d)
.venv/bin/python desktop/scripts/macos_signing.py stage-agent \
  "$app" "$agent" "$stage/local.alphonse.daemon.plist"
plutil -lint "$stage/local.alphonse.daemon.plist"
```

The command verifies the signed bundle and preserves the existing job's
arguments and environment. Keep the copy private. Installation is separate.
When active work has finished, retain the old plist for rollback and use
the existing deployment procedure to replace and reload the per-user job.
Remove the staged copy after deployment. The association alone grants no
permission.

Verify with a known, authorized test device and the same LaunchAgent
entry point. Check the app shown in System Settings → Privacy & Security →
Local Network. Record whether the operation reached the test device after
the user's choice. A Terminal test uses a different permission path.
A route entry or an errno 65 failure alone cannot establish a privacy denial.
Keep failed send attempts distinct from a successful lookup with zero matches.

## Future Developer ID distribution

Use Apple's [Developer ID](https://developer.apple.com/help/account/certificates/create-developer-id-certificates/)
and [notarization workflow](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow)
for releases to other Macs. This requires a paid membership, an installed
Developer ID Application identity, and a notarytool Keychain profile. Treat the
first move from local signing to this identity as another consent transition.

```bash
export ALPHONSE_SIGNING_MODE=developer-id
export ALPHONSE_DEVELOPER_ID_SHA1='<40 uppercase hex characters>'
export ALPHONSE_TEAM_ID='<10-character Apple Team ID>'
(cd desktop && npm run tauri:build -- --bundles app)
```

The paid build signs PyInstaller's embedded libraries with the selected
identity and signs both outer executables with hardened runtime and secure
timestamps. Check the resulting bundle on a clean Mac with the bundled daemon
smoke test. Confirm native libraries load and each installation gets independent
owner setup. Never include a household database, credentials or signing key.

Only the following explicit command sends a copy to Apple. Use the bundle
path from the release commands above and a new output path.

```bash
.venv/bin/python desktop/scripts/macos_signing.py notarize "$app" \
  "Alphonse-Desktop.zip" --keychain-profile "alphonse-notary"
```

The command checks submission readiness, waits for acceptance, staples and
validates the ticket, checks distribution policy, then archives the stapled
copy. Review the notary log by submission ID. Test the downloaded ZIP on a
clean Mac before sharing. The local tests simulate the paid service.

## Regression tests

```bash
ALPHONSE_TEST_SIGNING=1 .venv/bin/python -m pytest -q tests/test_macos_signing.py
```

The opt-in test creates disposable keychains, signs two different executable
fixtures with the same key and rejects a third signed with a different key.
It does not exercise macOS consent prompts.

### Local verification on December 16, 2026

On macOS 27.2.1 the transition from ad hoc signing to the local certificate
triggered a Documents prompt. After consent, the daemon read an existing
workspace configuration file. A separate rebuild changed both executable
code hashes. Both components passed the bidirectional requirement check.
The second installation started a new daemon under the same launch service,
which read the same contents and modification time. The macOS privacy log
showed an allowed Documents request and no new prompt on that update.
Both candidates passed the disposable daemon startup and shutdown check.

This verifies Documents for this Mac and launch method. Other privacy
services, a different Mac and actual Developer ID signing and notarization
remain unverified.
