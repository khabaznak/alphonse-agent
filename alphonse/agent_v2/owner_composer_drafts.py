"""Owner-scoped durable drafts for recovering an interrupted follow-up send.

Saving a draft does not enqueue or execute work. Draft IDs are immutable and
must be reused as follow-up request IDs. Explicit deletion erases the text.
"""
import hashlib
import hmac

from alphonse.agent_v2.owner_followups import OwnerFollowups, _id


class OwnerComposerDrafts(OwnerFollowups):
    def _authorize(self, conn):
        super()._authorize(conn)
        conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_composer_drafts (
            id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, peer_uid INTEGER NOT NULL,
            active_message_id TEXT NOT NULL, prompt TEXT NOT NULL,
            resolution TEXT NOT NULL DEFAULT 'unresolved' CHECK(resolution IN ('unresolved','not_submitted','submitted'))) STRICT''')
        conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_composer_tombstones (
            id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, peer_uid INTEGER NOT NULL) STRICT''')

    def save(self, draft_id, active_message_id, prompt):
        draft_id, active_message_id = _id(draft_id), _id(active_message_id)
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode('utf-8')) > 16384:
            raise ValueError('owner_draft_invalid')
        prompt = prompt.strip()
        with self.queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self._authorize(conn)
            if conn.execute('SELECT 1 FROM v2_owner_composer_tombstones WHERE id=?', (draft_id,)).fetchone():
                raise ValueError('owner_draft_closed')
            existing = conn.execute('SELECT * FROM v2_owner_composer_drafts WHERE id=?', (draft_id,)).fetchone()
            if existing:
                if (existing['owner_id'], existing['peer_uid'], existing['active_message_id'], existing['prompt']) != (self.owner, self.peer_uid, active_message_id, prompt):
                    raise ValueError('owner_draft_invalid')
                return {'id': draft_id, 'status': 'saved'}
            if conn.execute('''SELECT 1 FROM v2_trusted_owner_ingress WHERE message_id=? AND owner_id=? AND peer_uid=?''',
                            (active_message_id, self.owner, self.peer_uid)).fetchone() is None:
                raise ValueError('owner_draft_invalid')
            # A submitted copy is history, not an outstanding draft.
            count = conn.execute("""SELECT count(*) FROM v2_owner_composer_drafts
                WHERE owner_id=? AND resolution!='submitted'""", (self.owner,)).fetchone()[0]
            if count >= 100:
                # A watch never persists receipts. Recover capacity at the
                # writing boundary before refusing to save a new draft.
                unresolved = conn.execute("""SELECT * FROM v2_owner_composer_drafts WHERE
                    owner_id=? AND peer_uid=? AND resolution='unresolved'""", (self.owner, self.peer_uid)).fetchall()
                for item in unresolved:
                    if self._resolve(conn, item, explicit=False) == 'submitted':
                        count -= 1
                if count >= 100:
                    raise ValueError('owner_draft_limit')
            conn.execute('INSERT INTO v2_owner_composer_drafts (id,owner_id,peer_uid,active_message_id,prompt) VALUES (?,?,?,?,?)',
                         (draft_id, self.owner, self.peer_uid, active_message_id, prompt))
            return {'id': draft_id, 'status': 'saved'}

    def list_drafts(self):
        with self.queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self._authorize(conn)
            return self._list_drafts_locked(conn, persist=True)

    def _list_drafts_locked(self, conn, *, persist=False):
        """Watched reads derive submitted status without resolving the stored draft."""
        rows = conn.execute('''SELECT id,active_message_id,prompt,resolution FROM v2_owner_composer_drafts
            WHERE owner_id=? AND peer_uid=? ORDER BY rowid''', (self.owner, self.peer_uid)).fetchall()
        items = [dict(row) for row in rows]
        for item in items:
            if item['resolution'] == 'unresolved':
                item['resolution'] = self._resolve(conn, item, explicit=False, persist=persist)
        return {'items': items}

    def _resolve(self, conn, draft, *, explicit, persist=True):
        """A poll between save and acceptance must never close the request ID.

        The immutable content digest survives release and removal. Match it as
        well as the owner, peer and parent before treating either receipt as
        proof. Only an explicit check can fence a missing submission.
        """
        draft_id = draft['id']
        receipt = conn.execute('''SELECT owner_id,peer_uid,active_message_id,prompt_digest
            FROM v2_owner_held_followups WHERE id=?''', (draft_id,)).fetchone()
        if receipt is None and conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_steering'").fetchone():
            receipt = conn.execute('''SELECT owner_id,peer_uid,message_id,content_digest
                FROM v2_owner_steering WHERE id=?''', (draft_id,)).fetchone()
        if receipt is not None:
            digest = hashlib.sha256((draft_id + '\0' + draft['prompt']).encode()).hexdigest()
            if (tuple(receipt[:3]) != (self.owner, self.peer_uid, draft['active_message_id'])
                    or not hmac.compare_digest(receipt[3].encode(), digest.encode())):
                if explicit:
                    raise ValueError('owner_draft_unresolved')
                return 'unresolved'
            resolution = 'submitted'
        elif explicit:
            resolution = 'not_submitted'
        else:
            return 'unresolved'
        if persist:
            conn.execute('UPDATE v2_owner_composer_drafts SET resolution=? WHERE id=?', (resolution, draft_id))
        return resolution

    def reconcile(self, draft_id):
        draft_id = _id(draft_id)
        with self.queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self._authorize(conn)
            row = conn.execute('SELECT * FROM v2_owner_composer_drafts WHERE id=? AND owner_id=? AND peer_uid=?',
                               (draft_id, self.owner, self.peer_uid)).fetchone()
            if row is None:
                raise ValueError('owner_draft_invalid')
            resolution = row['resolution']
            if resolution == 'unresolved':
                resolution = self._resolve(conn, row, explicit=True)
            return {'id': draft_id, 'resolution': resolution}

    def delete_draft(self, draft_id):
        draft_id = _id(draft_id)
        with self.queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self._authorize(conn)
            row = conn.execute('SELECT * FROM v2_owner_composer_drafts WHERE id=? AND owner_id=? AND peer_uid=?',
                               (draft_id, self.owner, self.peer_uid)).fetchone()
            if row is None or (row['resolution'] == 'unresolved'
                               and self._resolve(conn, row, explicit=False) != 'submitted'):
                raise ValueError('owner_draft_unresolved')
            conn.execute('INSERT OR IGNORE INTO v2_owner_composer_tombstones VALUES (?,?,?)',
                         (draft_id, self.owner, self.peer_uid))
            conn.execute('DELETE FROM v2_owner_composer_drafts WHERE id=? AND owner_id=? AND peer_uid=?',
                         (draft_id, self.owner, self.peer_uid))
            return {'id': draft_id, 'status': 'deleted'}
