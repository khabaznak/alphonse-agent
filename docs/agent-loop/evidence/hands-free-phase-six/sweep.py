"""Run from the repository root using python -m or PYTHONPATH=. with an unused journal path."""
import argparse
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from alphonse.agent_v2.evaluation import dojo_reminder_load as load


def run(journal):
    # Keep each four-second check identical. Vary the time offered to the daemon
    # and the sleep inside the second review. No event forces an ordering.
    with journal.open("x", encoding="utf-8") as out:
        for variant, lead, delay in product(("complete", "revision"), (1.5, 2.9), (0.35, 1.8)):
            trial = load.Trial(variant, "review", lead=lead, delay=delay)
            with patch.dict(load.TRIALS, {"sweep": trial}):
                row = load.run("sweep")
            print(json.dumps(row, sort_keys=True), file=out, flush=True)
            print(variant, lead, delay, row["received_lead_seconds"], row["schedule_states"], flush=True)
            assert row["review_reached"] and not row["result"]["timed_out"]
            assert not row["result"]["missed_window"] and not row["failures"]
            assert row["original_attempts"] + int(row["original_suppressed"]) == 1
            assert row["replacement_attempts"] == int(variant == "revision" and row["original_suppressed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    run(parser.parse_args().journal)
