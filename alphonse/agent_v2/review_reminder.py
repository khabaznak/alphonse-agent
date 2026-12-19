"""Create one independent Desktop reminder from a verified review preview."""

from .commitment_recovery import inventory
from .owner_desktop_reminders import OwnerDesktopReminders


def create_from_review(conn, owner, *, id, version, request_id, message, due_at, now):
    """The caller holds BEGIN IMMEDIATE through verification and creation.

    A stable request ID per original occurrence lets the ordinary reminder
    store reject a competing draft, including when the first reply was lost.
    """
    item = next((row for row in inventory(conn, owner, now=now)['items']
                 if row['id'] == id and row['version'] == version), None)
    if not item or not request_id or item.get('reminder_request_id') != request_id:
        raise ValueError('review_reminder_unavailable')
    if not item['can_create_reminder']:
        # Only an exact replay may reach create_locked with a saved receipt.
        saved = conn.execute('''SELECT 1 FROM owner_desktop_reminders
            WHERE owner_id=? AND request_id=?''', (owner, request_id)).fetchone()
        if not saved:
            raise ValueError('review_reminder_unavailable')
    return OwnerDesktopReminders.create_locked(conn, owner, message, due_at, request_id, now=now)
