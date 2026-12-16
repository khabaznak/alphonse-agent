"""Offline release policy checks and an opt-in macOS test using disposable keys."""

import os
from pathlib import Path
import plistlib
import shutil
import sys

import pytest

from desktop.scripts import macos_signing as signing


FP = "A" * 40
TEAM = "AB12CD34EF"


@pytest.fixture
def local(tmp_path, monkeypatch):
    pin = tmp_path / "local.sha1"
    monkeypatch.setattr(signing, "local_pin", lambda: pin)
    monkeypatch.setattr(signing, "login_keychain", lambda: tmp_path / "test.keychain-db")
    return pin


def test_no_silent_key_change_or_fallback(local, monkeypatch):
    with pytest.raises(signing.SigningError, match="init-local"):
        signing.preflight("local")
    local.write_text(FP)
    with pytest.raises(signing.SigningError, match="Already configured"):
        signing.initialize()
    for status in ("", " (CSSMERR_TP_NOT_TRUSTED)", " (CSSMERR_TP_CERT_EXPIRED)"):
        listing = f'  1) {FP} "Alphonse Local Release"{status}\n'
        monkeypatch.setattr(signing, "run", lambda *args: listing)
        if "EXPIRED" in status:
            with pytest.raises(signing.SigningError):
                signing.preflight("local")
        else:
            assert signing.preflight("local") == FP
    local.write_text("B" * 40)
    with pytest.raises(signing.SigningError):
        signing.preflight("local")
    with pytest.raises(signing.SigningError):
        signing.preflight("adhoc")


@pytest.mark.parametrize("identity", [
    "Apple Development: Example (AB12CD34EF)",
    "Developer ID Application: Example (OTHER12345)",
    "Alphonse Local Release",
    "Developer ID Application: Example (AB12CD34EF)",
])
def test_developer_id_requires_matching_distribution_team(monkeypatch, identity):
    monkeypatch.setenv("ALPHONSE_TEAM_ID", TEAM)
    monkeypatch.setenv("ALPHONSE_DEVELOPER_ID_SHA1", FP)

    def listing(*args):
        assert "-v" in args
        return f'  1) {FP} "{identity}"\n'

    monkeypatch.setattr(signing, "run", listing)
    if identity == f"Developer ID Application: Example ({TEAM})":
        assert signing.preflight("developer-id") == FP
    else:
        with pytest.raises(signing.SigningError):
            signing.preflight("developer-id")


def app_fixture(path):
    macos = path / "Contents/MacOS"
    macos.mkdir(parents=True)
    (path / "Contents/Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": signing.APP_ID, "CFBundleExecutable": "alphonse-desktop",
        "CFBundlePackageType": "APPL",
    }))
    return macos


def test_reject_linked_daemon_before_signing(tmp_path):
    app = tmp_path / "test.app"
    macos = app_fixture(app)
    (macos / "alphonse-desktop").touch()
    (macos / "alphonse-daemon").symlink_to(macos / "alphonse-desktop")
    with pytest.raises(signing.SigningError, match="linked"):
        signing.components(app)


def test_local_build_cannot_submit_to_apple(tmp_path, monkeypatch):
    monkeypatch.setattr(signing, "run", lambda *args: pytest.fail("external call"))
    with pytest.raises(signing.SigningError, match="developer-id"):
        signing.notarize(tmp_path, tmp_path / "test.zip", "profile", "local")


def test_paid_signs_inside_out_and_checks_chain_on_both_executables(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHONSE_TEAM_ID", TEAM)
    app = tmp_path / "test.app"
    macos = app_fixture(app)
    daemon = macos / "alphonse-daemon"
    daemon.touch()
    (macos / "alphonse-desktop").touch()
    commands = []

    def fake(*args):
        commands.append(args)
        if "-r-" in args:
            return "designated => anchor apple generic"
        if "-dvvv" in args:
            return f"TeamIdentifier={TEAM}\nflags=0x10000(runtime)\nTimestamp=now"
        return ""

    monkeypatch.setattr(signing, "run", fake)
    signing.sign(app, "developer-id", FP)
    assert [cmd[-1] for cmd in commands if "--sign" in cmd] == [daemon, app]
    assert all("--timestamp" in cmd and "runtime" in cmd for cmd in commands[:2])
    checks = [cmd[-2] for cmd in commands if "--all-architectures" in cmd]
    assert len(checks) == 2
    assert all("anchor apple generic" in check and TEAM in check and "100.6.1.13" in check
               for check in checks)


@pytest.mark.parametrize("accepted", [False, True])
def test_distribution_archive_only_after_approval_and_validation(monkeypatch, tmp_path, accepted):
    calls = []
    monkeypatch.setattr(signing, "preflight", lambda mode: FP)
    monkeypatch.setattr(signing, "verify", lambda *args: calls.append("verify"))

    def fake(*args):
        if args[0] == "/usr/bin/ditto":
            if "-k" in args:
                Path(args[-1]).write_text(Path(args[-1]).name)
            return ""
        calls.append(args[1])
        if args[1] == "notarytool":
            assert "--wait" in args and "--keychain-profile" in args
            return '{"status":"Accepted"}' if accepted else '{"status":"Invalid"}'
        return ""

    monkeypatch.setattr(signing, "run", fake)
    dest = tmp_path / "out.zip"
    if accepted:
        signing.notarize(tmp_path / "test.app", dest, "profile", "developer-id")
        assert dest.read_text() == "stapled.zip"
        assert calls == ["verify", "notary-submission", "notarytool", "stapler", "stapler",
                         "verify", "distribution"]
    else:
        with pytest.raises(signing.SigningError):
            signing.notarize(tmp_path / "test.app", dest, "profile", "developer-id")
        assert not dest.exists()
        assert "stapler" not in calls


@pytest.mark.skipif(sys.platform != "darwin" or os.environ.get("ALPHONSE_TEST_SIGNING") != "1",
                    reason="opt in to disposable macOS Keychain tests")
def test_two_different_macos_builds_and_a_wrong_key(tmp_path, local, monkeypatch):
    """Use system binaries as disposable Mach-O fixtures. Never touch the login keychain."""
    for index, name in enumerate(("first", "next", "wrong")):
        app = tmp_path / f"{name}.app"
        macos = app_fixture(app)
        for exe in ("alphonse-desktop", "alphonse-daemon"):
            shutil.copy("/usr/bin/true" if index == 0 else "/usr/bin/false", macos / exe)
    for number, apps in enumerate((["first", "next"], ["wrong"])):
        keychain = tmp_path / f"{number}.keychain-db"
        monkeypatch.setattr(signing, "login_keychain", lambda: keychain)
        signing.run(signing.SECURITY, "create-keychain", "-p", "", keychain)
        try:
            signing.initialize()
            fp = signing.preflight("local")
            for name in apps:
                signing.sign(tmp_path / f"{name}.app", "local", fp)
        finally:
            signing.run(signing.SECURITY, "delete-keychain", keychain)
        local.unlink()
    signing.check_update(tmp_path / "first.app", tmp_path / "next.app")
    with pytest.raises(signing.SigningError):
        signing.check_update(tmp_path / "first.app", tmp_path / "wrong.app")
