"""Run one timer in the packaged owner daemon without launching any audio player."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from alphonse.agent_v2.ipc import V2DaemonClient
from alphonse.agent_v2.users import V2UserStore


def digest(file):
    with file.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def profile(root):
    database = root / "test.sqlite3"
    sock = root / "test.sock"
    users = V2UserStore(database)
    users.set_workspace_root(root / "workspace")
    owner = users.onboard(display_name="Audio Dojo", users_root=root / "users")
    users.set_timezone("UTC", owner.user_id)
    return {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(root),
        "CFFIXED_USER_HOME": str(root),
        "TMPDIR": str(root),
        "ALPHONSE_V2_DB_PATH": str(database),
        "ALPHONSE_V2_SOCKET_PATH": str(sock),
    }


def ready(env, process):
    client = V2DaemonClient(Path(env["ALPHONSE_V2_SOCKET_PATH"]), timeout_sec=2)
    deadline = time.monotonic() + 50
    while time.monotonic() < deadline and process.poll() is None:
        try:
            if client.runtime_identity()["loop_status"] == "configured_worker_alive":
                assert client.status()["persistence"]["database_path"] == env["ALPHONSE_V2_DB_PATH"]
                return client
        except (OSError, RuntimeError):
            pass
        time.sleep(0.1)
    raise RuntimeError("Disposable packaged daemon unavailable")


def run(bundle):
    root = Path(__file__).resolve().parents[5]
    subprocess.run([sys.executable, root / "desktop/scripts/macos_signing.py", "verify", bundle],
                   check=True, stdout=subprocess.DEVNULL, env={**os.environ, "ALPHONSE_SIGNING_MODE": "local"})
    binary = bundle / "Contents/MacOS/alphonse-daemon"
    with TemporaryDirectory(prefix="sidecar432-", dir="/private/tmp") as tmp:
        env = profile(Path(tmp))
        process = subprocess.Popen([binary], cwd=tmp, env=env, start_new_session=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            client = ready(env, process)
            assert client.request("owner_timer_list") == {"sessions": [], "cues": []}
            duration = 2000
            start = client.request("owner_timer_start", request_id=uuid4().hex, title="Audio Dojo",
                                   phases=[{"label": "Smoke", "duration_ms": duration}])["session"]
            ack = time.monotonic_ns()
            cues = []
            while (time.monotonic_ns() - ack) / 1e6 < duration + 500:
                result = client.request("owner_timer_list")
                elapsed = (time.monotonic_ns() - ack) / 1e6
                for cue in result["cues"]:
                    assert cue["session_id"] == start["id"] and cue["kind"] == "elapsed"
                    cues.append(round(elapsed - duration, 3))
                time.sleep(0.01)
            end = client.request("owner_timer_get", session_id=start["id"])["session"]
            assert len(cues) == 1 and end["status"] == "elapsed"
            assert end["issued_cues"] == 1 and end["missed_cues"] == end["uncertain_cues"] == 0
            try:
                client.stop()
            except json.JSONDecodeError as error:
                if error.doc:
                    raise
            assert process.wait(timeout=20) == 0
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
        return dict(desktop_sha256=digest(binary.with_name("alphonse-desktop")),
                    daemon_sha256=digest(binary), local_signature_verified=True,
                    disposable_db_verified=True, duration_ms=duration, pickup_lag_ms=cues,
                    state=end["status"], issued=end["issued_cues"], missed=end["missed_cues"],
                    uncertain=end["uncertain_cues"], exit_code=process.returncode)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)), indent=2))
