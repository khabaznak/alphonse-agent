"""Build-time macOS signing. No private key, trust override or household data in the app."""

import argparse
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone

APP_ID = "local.alphonse.desktop"
DAEMON_ID = APP_ID + ".daemon"
REVIEW_ID = APP_ID + ".private-review"
LOCAL_NAME = "Alphonse Local Release"
SECURITY = "/usr/bin/security"
CODESIGN = "/usr/bin/codesign"


class SigningError(Exception):
    pass


def run(*args, **kw):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if result.returncode:
        raise SigningError(f"{Path(args[0]).name} {args[1]} failed ({result.returncode}): {result.stdout.strip()}")
    return result.stdout


def create_local(keychain):
    """Import one non-exportable key. Pass the PEM through an anonymous file descriptor."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    existing = run(SECURITY, "find-certificate", "-a", "-c", LOCAL_NAME, "-Z", keychain)
    if existing.strip():
        raise SigningError("Local certificate already exists. Recover the signing pin instead of rotating the key.")
    key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, LOCAL_NAME)])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .serial_number(x509.random_serial_number()).public_key(key.public_key())
            .not_valid_before(now).not_valid_after(now + timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False),
                           critical=True)
            .add_extension(x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.CODE_SIGNING]), critical=True)
            .sign(key, hashes.SHA256()))
    pem = serialization.Encoding.PEM
    with tempfile.TemporaryFile() as data:
        data.write(cert.public_bytes(pem))
        data.write(key.private_bytes(pem, serialization.PrivateFormat.TraditionalOpenSSL,
                                     serialization.NoEncryption()))
        data.seek(0)
        fd = data.fileno()
        run(SECURITY, "import", f"/dev/fd/{fd}", "-f", "pemseq", "-k", keychain, "-x",
            "-T", CODESIGN, pass_fds=(fd,))
    return cert.fingerprint(hashes.SHA1()).hex().upper()


def local_pin():
    return Path.home() / "Library/Application Support/Alphonse/Signing/local.sha1"


def login_keychain():
    path = Path.home() / "Library/Keychains/login.keychain-db"
    if not path.is_file() or path.is_symlink():
        raise SigningError("Login Keychain unavailable.")
    return path


def initialize():
    pin = local_pin()
    if pin.exists() or pin.is_symlink():
        raise SigningError("Already configured. Use preflight to verify the existing identity.")
    pin.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    fingerprint = create_local(login_keychain())
    with pin.open("x") as file:
        file.write(fingerprint + "\n")
    print(f"Local signing identity pinned in {pin}")


def preflight(mode):
    if mode == "local":
        if not local_pin().is_file():
            raise SigningError("Run macos_signing.py init-local once on this Mac.")
        fingerprint = local_pin().read_text().strip()
        listing = run(SECURITY, "find-identity", "-p", "codesigning", login_keychain())
        # A self-signed leaf is intentionally not an Apple-trusted distribution identity.
        expected = re.escape(LOCAL_NAME) + r'"(?: \(CSSMERR_TP_NOT_TRUSTED\))?'
    elif mode == "developer-id":
        fingerprint = os.environ.get("ALPHONSE_DEVELOPER_ID_SHA1", "")
        team = os.environ.get("ALPHONSE_TEAM_ID", "")
        if not re.fullmatch(r"[A-Z0-9]{10}", team):
            raise SigningError("Set ALPHONSE_TEAM_ID to your Apple Team ID.")
        listing = run(SECURITY, "find-identity", "-v", "-p", "codesigning")
        expected = rf'Developer ID Application: .+ \({team}\)"'
    else:
        raise SigningError("Choose local or developer-id signing.")
    if not re.fullmatch(r"[0-9A-F]{40}", fingerprint) or not re.search(
            rf'^\s*\d+\) {fingerprint} "{expected}$', listing, re.MULTILINE):
        raise SigningError("Expected signing identity unavailable. Refusing to change identities.")
    return fingerprint


def components(bundle, *, require_network_usage=True):
    contents = bundle / "Contents"
    daemon = contents / "MacOS/alphonse-daemon"
    desktop = contents / "MacOS/alphonse-desktop"
    for path in (bundle, contents, daemon.parent, daemon, desktop, contents / "Info.plist"):
        if path.is_symlink() or not path.exists():
            raise SigningError(f"Missing or linked app component: {path}")
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    if info.get("CFBundleIdentifier") != APP_ID or info.get("CFBundleExecutable") != desktop.name:
        raise SigningError("Unexpected application identity.")
    usage = info.get("NSLocalNetworkUsageDescription")
    if require_network_usage and (not isinstance(usage, str) or not usage.strip()):
        raise SigningError("Missing NSLocalNetworkUsageDescription in the Desktop bundle.")
    nested = [(daemon, DAEMON_ID)]
    helper = daemon.parent / "alphonse-private-review"
    if helper.is_symlink() or (helper.exists() and not helper.is_file()):
        raise SigningError("Invalid private review helper.")
    if helper.exists():
        nested.append((helper, REVIEW_ID))
    return [*nested, (bundle, APP_ID)]


def requirement(path):
    output = run(CODESIGN, "-d", "-r-", path)
    for line in output.splitlines():
        if line.startswith("designated => "):
            return line.removeprefix("designated => ")
    raise SigningError(f"No designated requirement for {path}")


def verify(bundle, mode, fingerprint):
    for path, identifier in components(bundle):
        expected = f'identifier "{identifier}" and certificate leaf = H"{fingerprint.lower()}"'
        if mode == "developer-id":
            # Check the actual Apple chain and Developer ID Application certificate
            # extension independently of any requirement supplied by the bundle.
            team = os.environ["ALPHONSE_TEAM_ID"]
            expected += (f' and anchor apple generic and certificate leaf[subject.OU] = "{team}"'
                         ' and certificate leaf[field.1.2.840.113635.100.6.1.13] exists')
        run(CODESIGN, "--verify", "--strict", "--all-architectures", "-R=" + expected, path)
        dr = requirement(path)
        if mode == "local":
            if dr != expected:
                raise SigningError(f"Unexpected local signing requirement for {identifier}")
        else:
            details = run(CODESIGN, "-dvvv", path)
            if (f"TeamIdentifier={team}" not in details.splitlines() or
                    not re.search(r"flags=.*\bruntime\b", details) or "Timestamp=" not in details
                    or "anchor apple generic" not in dr or "cdhash" in dr):
                raise SigningError(f"Invalid Developer ID signature for {identifier}")
    run(CODESIGN, "--verify", "--deep", "--strict", bundle)


def check_update(previous, candidate):
    """Test each version against the other's actual macOS designated requirement."""
    for bundle in (previous, candidate):
        run(CODESIGN, "--verify", "--deep", "--strict", bundle)
    installed = components(previous, require_network_usage=False)
    # Legacy builds lack the optional helper. Always compare both core
    # identities and compare the nested helper when both versions have it.
    updated = {identifier: path for path, identifier in components(candidate)}
    for before, identifier in installed:
        if identifier == REVIEW_ID and identifier not in updated:
            continue
        after = updated[identifier]
        for source, target in ((before, after), (after, before)):
            dr = requirement(source)
            if "cdhash" in dr:
                raise SigningError(f"{identifier} is tied to one build. Expect fresh consent on migration.")
            run(CODESIGN, "--verify", "--strict", "-R=" + dr, target)
        print(f"{identifier}: compatible across updates")


def stage_agent(bundle, source, destination):
    """Prepare a private copy for legacy per-user launchd jobs. Never reload the running job."""
    daemon, _ = components(bundle)[0]
    job = plistlib.loads(source.read_bytes())
    if not isinstance(job, dict) or job.get("Label") != "local.alphonse.daemon":
        raise SigningError("Expected the Alphonse daemon LaunchAgent.")
    arguments = job.get("ProgramArguments")
    first = arguments[0] if isinstance(arguments, list) and arguments else None
    if job.get("Program", first) != str(daemon.absolute()) or "BundleProgram" in job:
        raise SigningError("LaunchAgent must run the bundled Alphonse daemon directly.")
    key = "AssociatedBundleIdentifiers"
    if key in job and job[key] not in (APP_ID, [APP_ID]):
        raise SigningError("Refusing to replace an existing LaunchAgent association.")
    job[key] = [APP_ID]
    # A user-maintained plist may contain private environment values.
    data = plistlib.dumps(job, sort_keys=False)
    with open(destination, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
        file.write(data)


def sign(bundle, mode, fingerprint):
    flags = (["--keychain", login_keychain(), "--timestamp=none"] if mode == "local"
             else ["--options", "runtime", "--timestamp"])
    for path, identifier in components(bundle):
        run(CODESIGN, "--force", "--sign", fingerprint, "--identifier", identifier, *flags, path)
    verify(bundle, mode, fingerprint)


def notarize(bundle, destination, profile, mode):
    """Explicit, paid-only submission. Publish a fresh archive with the stapled ticket."""
    if mode != "developer-id" or not profile.strip():
        raise SigningError("Submission requires developer-id mode and a notarytool Keychain profile.")
    if destination.suffix != ".zip" or destination.exists() or destination.is_symlink():
        raise SigningError("Choose a new .zip destination.")
    fingerprint = preflight(mode)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "Alphonse Desktop.app"
        run("/usr/bin/ditto", bundle, staged)
        verify(staged, mode, fingerprint)
        run("/usr/bin/syspolicy_check", "notary-submission", staged)
        archive = ["/usr/bin/ditto", "-c", "-k", "--keepParent", staged]
        upload = Path(tmp) / "submission.zip"
        run(*archive, upload)
        receipt = json.loads(run("/usr/bin/xcrun", "notarytool", "submit", upload, "--wait",
                                 "--keychain-profile", profile, "--output-format", "json"))
        print(f"Apple submission {receipt.get('id')}: {receipt.get('status')}")
        if receipt.get("status") != "Accepted":
            raise SigningError("Check the notarytool log for this submission.")
        for action in ("staple", "validate"):
            run("/usr/bin/xcrun", "stapler", action, staged)
        verify(staged, mode, fingerprint)
        run("/usr/bin/syspolicy_check", "distribution", staged)
        ready = Path(tmp) / "stapled.zip"
        run(*archive, ready)
        os.link(ready, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-local")
    commands.add_parser("preflight")
    for name in ("sign", "verify"):
        commands.add_parser(name).add_argument("bundle", type=Path)
    update = commands.add_parser("check-update")
    update.add_argument("previous", type=Path)
    update.add_argument("candidate", type=Path)
    stage = commands.add_parser("stage-agent", help="Prepare an associated LaunchAgent copy without installing it")
    stage.add_argument("bundle", type=Path)
    stage.add_argument("source", type=Path)
    stage.add_argument("destination", type=Path)
    submit = commands.add_parser("notarize", help="Upload a Developer ID release to Apple")
    submit.add_argument("bundle", type=Path)
    submit.add_argument("destination", type=Path)
    submit.add_argument("--keychain-profile", required=True)
    args = parser.parse_args()
    if sys.platform != "darwin":
        raise SigningError("macOS required.")
    mode = os.environ.get("ALPHONSE_SIGNING_MODE", "local")
    if args.command == "check-update":
        check_update(args.previous, args.candidate)
    elif args.command == "notarize":
        notarize(args.bundle, args.destination, args.keychain_profile, mode)
    elif args.command == "init-local":
        if mode != "local":
            raise SigningError("Local setup requires local mode.")
        initialize()
        preflight(mode)
    elif args.command == "preflight":
        print(preflight(mode))
    else:
        fingerprint = preflight(mode)
        if args.command == "stage-agent":
            verify(args.bundle, mode, fingerprint)
            stage_agent(args.bundle, args.source, args.destination)
            print("Staged LaunchAgent copy. The running job and privacy settings are unchanged.")
        elif args.command == "sign":
            sign(args.bundle, mode, fingerprint)
        else:
            verify(args.bundle, mode, fingerprint)
        print(f"Verified {mode} signatures on Desktop and daemon.")


if __name__ == "__main__":
    try:
        main()
    except (SigningError, OSError, json.JSONDecodeError, plistlib.InvalidFileException) as error:
        sys.exit(f"Alphonse signing failed: {error}")
