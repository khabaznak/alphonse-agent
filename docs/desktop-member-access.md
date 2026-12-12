# Desktop member access

This is a local, opt-in path for two separate private OS accounts on the same
Mac. One administers the household. A second account may receive a temporary
grant to ask single-turn questions about shared household information, review
its own earlier preferences and edit its own saved preferences. It cannot
use the owner's conversation, private integrations, Telegram, history, tasks,
projects, desktop tools or administration commands.

## Setup and trust

1. As the household administrator, open Settings → People and select an active
   member account. Review the shared information in Household profile before
   granting access. Shared notes may include material adopted from legacy files.
2. Enter the member's *Mac account name*. Review the name and the corresponding
   Alphonse user. Grant access only if the person controls this private Mac
   account. Any process running as that OS account can use the grant.
3. Keep the owner daemon running. In the other Mac login, open Desktop setup,
   choose **Join a household** and enter the administrator's Mac account name.
   Use the account name supplied by the administrator. No password or bearer
   token is exchanged between people.
4. End the session from the member window or revoke access in People. Signing
   out ends this session. A new session remains possible until revocation,
   grant expiry, an account change or server restart.

Access uses the administrator's configured inference provider and may consume
its quota. The provider can see each member request, the member's preferences
and relevant shared information. Grant only with consent for that use. Keep
the database, workspace, legacy profiles and backups private to the owner OS
account. A directory above the resolved database must be owned by the daemon
user and deny traversal to group and others. This check also covers colocated
WAL and SHM files. It does not change any permissions or audit ACLs, backups,
other hard links, external storage or a compromised host. The OS administrator
and the household daemon are trusted.

## Authority contract

- [Owner IPC](../alphonse/agent_v2/ipc.py) checks the kernel peer on the
  existing owner socket. Only the active designated administrator may use
  `desktop_member_access` to grant, inspect or revoke. A request's user field
  is a stale-identity check. The member is a registered, active, non-owner
  with the member role. An owner role switch or a linked relationship cannot
  produce member access.
- [Member IPC](../alphonse/agent_v2/desktop_members.py) starts a separate
  listener at `/tmp/alphonse-members-<owner uid>/v1.sock` only after an
  approved grant. The parent directory is owned by the host and has mode
  0711. The socket admits local connections, then rejects unauthorized peers
  before reading any request. It has no fallback to the owner dispatcher.
  The [Tauri command](../desktop/src-tauri/src/member_access.rs) checks the
  server's kernel UID against the local login before sending any bytes.
- Use a regular local login with a standard interactive shell. System accounts,
  UID aliases, shared logins and a second session on the same owner login are
  outside the supported deployment. Canonical name and UID must round-trip.
  The supported UID range starts at 501 on macOS and 1000 on Linux and ends
  before 65534. This filters common service accounts. It cannot establish
  who is holding an unlocked computer.
- One grant per UID and member lasts up to eight hours to bound unattended
  access to one working day. Both monotonic and wall clocks enforce expiry.
  Regrant in People when needed. Each `member_open` rotates the random session.
  All subsequent requests require the same peer, current grant, current
  identity rows, member ID and session. `member_close` and `member_status`
  require this same identity. No session survives daemon restart.
- `member_context` admits only the member's own read, preview and save actions.
  Saves check the session again inside the SQLite write transaction.
  `member_ask` runs one [member turn](../alphonse/agent_v2/member_conversation.py)
  at a time per UID. The simple loop receives its own registry containing only
  the shared household reader. Its sections are people, relationships, note
  titles and note pages. The owner roster is unavailable. The loop revalidates
  the session for reads, model dispatch and publication. Changes to projected
  context withhold stale replies. The member may ask again after any update.
- The owner worker and private Telegram grants are separate. There is no
  member pickup through the owner outbox. Only a private reply on the original
  connection is supported. The member turn audit stores actor ID, task ID,
  status, timestamp, source revisions and page coordinates. The budget ledger
  records model and action usage. A completed model turn does not establish
  that a human saw it. Member turns do not enter owner history or resume
  after a disconnect. The transport reads one JSON line of up to 128 KiB
  and admits up to 16 concurrent handlers to bound untrusted socket input.
  Reconnect after an interruption and narrow an oversized request.

## Verification

[Member tests](../tests/test_desktop_members.py) run against disposable SQLite
storage and Unix sockets. Most inject the second UID and account lookup. The
Linux case drops the client to an independent kernel UID in a disposable
container. From the repository root, the following runs that case alongside
the controls without changing any host accounts.

```sh
docker run --rm \
  -v "$PWD/alphonse:/app/alphonse:ro" \
  -v "$PWD/tests/test_desktop_members.py:/app/test_desktop_members.py:ro" \
  -v "$PWD/requirements.txt:/app/requirements.txt:ro" \
  -w /app -e PYTHONDONTWRITEBYTECODE=1 -e ALPHONSE_DISPOSABLE_UID_TEST=1 \
  python:3.11-slim sh -c 'useradd -m -s /bin/sh fixturemember &&
    python -m pip install -q --disable-pip-version-check -r requirements.txt &&
    python -m pytest -p no:cacheprovider -q test_desktop_members.py --tb=short'
```

The Linux run passed all 24 checks. The local focused Python run passed 144
checks with the container case skipped. It covered the owner Settings and
conversation worker, the simple loop and private Telegram ingress, delivery,
daemon flow and Gmail permissions. [React tests](../desktop/src/HouseholdPeopleSettings.test.tsx)
exercise the entry and session UI with simulated IPC. The native Tauri suite
passed 21 tests on macOS. Inference was scripted and used no external provider.
These results leave the installed two-login macOS path and autonomous model
judgment unverified. Track independent review and remaining scope in
[issue #383](https://github.com/khabaznak/alphonse-agent/issues/383).
