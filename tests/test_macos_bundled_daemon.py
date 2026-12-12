"""Exercise the executable inside a built macOS app over disposable Unix IPC."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import pytest

from alphonse.agent_v2.ipc import V2DaemonClient


def _wait_for_worker(client, process):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Bundled daemon exited during startup with code {process.returncode}")
        try:
            identity = client.runtime_identity()
        except (OSError, RuntimeError, json.JSONDecodeError):
            pass  # The socket is created as the packaged worker starts.
        else:
            if identity.get("loop_status") == "configured_worker_alive":
                return
        time.sleep(0.2)
    raise RuntimeError("Bundled daemon did not start its owner worker within 45 seconds")


@pytest.mark.skipif(sys.platform != "darwin", reason="requires a macOS app bundle")
def test_bundled_daemon_starts_and_stops_over_ipc():
    configured_bundle = os.environ.get("ALPHONSE_MACOS_APP_BUNDLE")
    if not configured_bundle:
        pytest.skip("Set ALPHONSE_MACOS_APP_BUNDLE to a built Alphonse Desktop.app")

    bundle = Path(configured_bundle).resolve(strict=True)
    assert bundle.suffix == ".app" and (bundle / "Contents/Info.plist").is_file()
    executable = bundle / "Contents/MacOS/alphonse-daemon"
    assert executable.is_file() and os.access(executable, os.X_OK)
    assert "Mach-O" in subprocess.check_output(["/usr/bin/file", "-b", executable], text=True)

    # A short private path leaves room for the Unix socket on macOS.
    with TemporaryDirectory(prefix="alphonse-bundle-", dir="/private/tmp") as directory:
        root = Path(directory)
        socket_path = root / "daemon.sock"
        database = root / "daemon.sqlite3"
        env = {
            "HOME": directory,
            "TMPDIR": directory,
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "ALPHONSE_V2_SOCKET_PATH": str(socket_path),
            "ALPHONSE_V2_DB_PATH": str(database),
        }
        client = V2DaemonClient(socket_path, timeout_sec=1.0)
        log_path = root / "daemon.log"
        with log_path.open("wb") as log:
            process = subprocess.Popen([str(executable)], cwd=root, env=env, start_new_session=True,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                _wait_for_worker(client, process)
                assert client.ping() == {"service": "alphonse-v2-daemon", "status": "ready"}
                status = client.status()
                assert status["processor_alive"] is True
                assert Path(status["persistence"]["database_path"]) == database

                try:
                    assert client.stop() == {"status": "stopping"}
                except json.JSONDecodeError as error:
                    # Shutdown can close IPC before Stop writes its acknowledgement.
                    if error.doc:
                        raise
                assert process.wait(timeout=20) == 0
                with pytest.raises((FileNotFoundError, ConnectionRefusedError)):
                    client.ping()
            except (AssertionError, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                with log_path.open("rb") as diagnostic:
                    diagnostic.seek(max(0, log_path.stat().st_size - 8192))
                    output = diagnostic.read().decode(errors="replace")
                pytest.fail(f"{error!r}\nBundled daemon output:\n{output}", pytrace=False)
            finally:
                if process.poll() is None:
                    # The one-file bootloader and its child share this test-only group.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5)
