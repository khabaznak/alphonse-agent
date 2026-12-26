"""Reproduce paired results with Python 3.11 or newer. No runtime or provider access."""
from datetime import datetime
from pathlib import Path
from statistics import median
import json


ROOT = Path(__file__).resolve().parent
DIRECT = ("complete", "late_cancel", "partial", "unchanged", "unconfirmed")
MANAGED = ("revision", "retirement")
stamp = datetime.fromisoformat


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def metrics(rows):
    end = rows[-1]
    assert end["event"] == "finished" and not end["timed_out"]
    assert not end.get("missed_window")
    assert not any(row["event"] == "model_failure" for row in rows)
    calls = [row for row in rows if row["event"] == "model_decision"]
    first, *rest = [t["response_seconds"] for t in end["turn_timings"].values()]
    # These cases always offer the update after the conversational confirmation.
    assert end["fake_telegram_sends"][0]["elapsed"] >= first
    boundary = end["fake_telegram_sends"][0]["elapsed"]
    opening = [row for row in calls if row["router_end_s"] <= boundary]
    active = next(row for row in rows if row["event"] == "progress" and "active" in row["schedule_states"])
    observed = (stamp(active["at"]) - stamp(end["offered_at"])).total_seconds()
    return dict(confirmation=first, active=observed, followups=rest, calls=calls, opening=opening)


def report(label, cases):
    values = [metrics(read(ROOT / label / (name + ".jsonl"))) for name in cases]
    delays = [value["confirmation"] for value in values]
    replies = [t for value in values for t in [value["confirmation"], *value["followups"]]]
    print(label, ", ".join(cases))
    print(len(replies), "replies, total", round(sum(replies), 3), "median", round(median(replies), 3))
    print("confirmation total", round(sum(delays), 3), "median", round(median(delays), 3),
          "first active median", round(median(value["active"] for value in values), 3))
    for key in ("opening", "calls"):
        calls = [c for value in values for c in value[key]]
        print(key, len(calls), "reviews", sum(c.get("review") == "schedule_scope" for c in calls),
              "wording rejections", sum(c.get("wording_ok") is False for c in calls),
              "input/output", *(sum(c["usage"][k] for c in calls) for k in ("input_tokens", "output_tokens")))
    for name, value in zip(cases, values):
        print(name, round(value["active"], 3), round(value["confirmation"], 3),
              len(value["opening"]), [round(t, 3) for t in value["followups"]])


if __name__ == "__main__":
    for group in (DIRECT, MANAGED, DIRECT + MANAGED):
        for label in ("before", "after"):
            report(label, group)

    groups = {group: sorted((ROOT / group).glob("*.jsonl")) for group in ("before", "after", "qualify")}
    all_rows = [read(path) for paths in groups.values() for path in paths]
    calls = [r for journal in all_rows for r in journal if r["event"] == "model_decision"]
    print("Real model runs", len(all_rows), "calls", len(calls), "input/output",
          *(sum(r["usage"][k] for r in calls) for k in ("input_tokens", "output_tokens")))
    for path in groups["qualify"]:
        rows = read(path)
        end = rows[-1]
        assert end["event"] == "finished" and not end["timed_out"] and not end.get("missed_window")
        replies = [round(value["response_seconds"], 2) for value in end["turn_timings"].values()]
        print(path.stem, "calls", sum(row["event"] == "model_decision" for row in rows),
              "replies", replies, "states", [r["status"] for r in end["records"]])
        if path.stem in ("pending", "early", "elapsed"):
            assert end["matching_effects"] and len(replies) == 4
            print("  fourth offer leads", next(row["leads"] for row in rows
                                                  if row["event"] == "offer" and row["message_id"] == 4))
            print("  send lag", [r["send_lag_seconds"] for r in end["records"]])
