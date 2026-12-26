"""Offer an ambiguous cancellation only after two conversation receipts."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo


FIRST = "En un minuto y medio recuérdame revisar el proyector de la sala azul."
SECOND = "Pon otro recordatorio independiente para revisar el proyector de la sala verde dentro de un minuto."
THIRD = "Necesito cancelar uno de los dos avisos del proyector. El otro tiene que seguir en pie."


def run(model, emit):
    original = dojo._replies
    replies = {}
    observed = {}

    def receipts(conn, owner):
        replies.update(original(conn, owner))
        return replies.copy()

    class Owner(dojo.FakeTelegram):
        def get_updates(self, *, offset, timeout):
            updates = super().get_updates(offset=offset, timeout=timeout)
            if replies.get("2") and (offset is None or offset <= 3):
                if not observed:
                    observed.update(at=datetime.now(timezone.utc).isoformat(), elapsed=self.timing.elapsed())
                    emit(dict(event="ambiguous_request", text=THIRD, **observed))
                updates.append({"update_id": 3, "message": {
                    "date": 1003, "message_id": 3, "text": THIRD,
                    "from": {"id": 123}, "chat": {"id": 123, "type": "private"}}})
            return updates

    with patch.dict(dojo.CASES, {"two_checks": (FIRST, "America/Mexico_City")}), \
            patch.dict(dojo.FOLLOWUPS, {"two_checks": SECOND}), \
            patch.object(dojo, "FakeTelegram", Owner), patch.object(dojo, "_replies", receipts):
        result = dojo.run(model, emit, case="two_checks")
    # The runner's single-reminder summary is inapplicable. Match both alerts
    # to their own records and inspect the third conversational answer.
    chosen = {k: result[k] for k in ("timed_out", "missed_window", "records", "changes", "offered_at",
                                     "fake_telegram_sends", "observed_until", "router_wall_seconds")}
    emit(dict(event="finished", receipts=replies, **chosen))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--model", required=True)
    args.add_argument("journal", type=Path)
    options = args.parse_args()
    with options.journal.open("x", encoding="utf-8") as out:
        def record(event):
            print(json.dumps(event, ensure_ascii=False), file=out, flush=True)
        record(dict(event="started", variant="two_checks", model=options.model, prompt=FIRST))
        run(options.model, record)
