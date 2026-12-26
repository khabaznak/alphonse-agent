"""Profile serial Telegram rehearsals. Run with Python 3.11 or newer."""
from datetime import datetime
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
stamp = datetime.fromisoformat


def profile(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    end = rows[-1]
    assert end["event"] == "finished" and not end["timed_out"]
    assert not end.get("missed_window")
    calls = [r for r in rows if r["event"] == "model_decision"]
    assert not any(r["event"] == "model_failure" for r in rows)
    update = next((r for r in rows if r["event"] == "early_update"), None)
    # Polls give first observations. They are upper bounds on time to the write.
    progress = [r for r in rows if r["event"] == "progress"]
    created = next((stamp(r["at"]) for r in progress if "active" in r["schedule_states"]), None)
    changed = next((stamp(r["at"]) for r in progress if "cancelled" in r["schedule_states"]), None)
    offer = stamp(end["offered_at"])
    lead = effect = None
    if update:
        start = stamp(update["at"])
        lead = (stamp(end["original_due"]) - start).total_seconds()
        if changed:
            effect = (changed - start).total_seconds()
    replies = [t["response_seconds"] for t in end["turn_timings"].values()]
    return dict(name=path.stem, calls=calls, replies=replies,
                create=(created - offer).total_seconds() if created else None,
                lead=lead, effect=effect, lag=end.get("due_delivery_lag_seconds"))


def seconds(value):
    return "—" if value is None else f"{value:.2f}"


def report(label, cases):
    calls = [c for case in cases for c in case["calls"]]
    replies = [t for case in cases for t in case["replies"]]
    if not replies:
        return
    print(label, len(replies), "replies, total", seconds(sum(replies)), "median", seconds(median(replies)))
    print(len(calls), "calls,", sum(c.get("review") == "schedule_scope" for c in calls), "reviews,",
          sum(c.get("wording_ok") is False for c in calls), "wording rejections")
    for key in ("input_tokens", "output_tokens"):
        print(key, sum(c["usage"][key] for c in calls))
    print("router", seconds(sum(c["router_seconds"] for c in calls)))
    timings = [c["inference_timing"] for c in calls]
    for key in ("auth_s", "spawn_s", "process_s", "turn_started_by_s", "cached_input_tokens"):
        print(key, round(sum(t.get(key, 0) for t in timings), 4))
    for case in cases:
        print(case["name"], "responses", *map(seconds, case["replies"]),
              "first active", seconds(case["create"]), "lead", seconds(case["lead"]),
              "first cancelled", seconds(case["effect"]), "send lag", seconds(case["lag"]))


if __name__ == "__main__":
    control = [profile(p) for p in sorted((ROOT / "before").glob("*.jsonl"))]
    paired = [profile(ROOT / "trial" / (c["name"] + ".jsonl")) for c in control]
    assert all(len(a["replies"]) == len(b["replies"]) for a, b in zip(control, paired))
    report("Control", control)
    report("Matched candidate", paired)
    report("All initial candidate cases", [profile(p) for p in sorted((ROOT / "trial").glob("*.jsonl"))])
    repeat = [profile(p) for p in sorted((ROOT / "recheck").glob("*.jsonl"))]
    repeat_names = {c["name"] for c in repeat}
    if repeat_names:
        baseline = [c for c in control if c["name"] in repeat_names]
        assert len(baseline) == len(repeat)
        assert all(len(a["replies"]) == len(b["replies"]) for a, b in zip(baseline, repeat))
        report("Recheck subset on control", baseline)
        report("Integrated recheck", repeat)
        report("All standard serial cases", control + [profile(p) for p in sorted((ROOT / "trial").glob("*.jsonl"))] + repeat)
    ambiguity = ROOT / "ambiguity.jsonl"
    if ambiguity.exists():
        rows = [json.loads(line) for line in ambiguity.read_text(encoding="utf-8").splitlines()]
        end = rows[-1]
        assert end["event"] == "finished" and not end["timed_out"]
        calls = [r for r in rows if r["event"] == "model_decision"]
        third = next(r for r in rows if r["event"] == "ambiguous_request")
        answer = end["fake_telegram_sends"][int(end["receipts"]["3"]) - 101]
        print("Separate ambiguity probe", len(calls), "calls, third reply seconds",
              seconds(answer["elapsed"] - third["elapsed"]))
        for key in ("input_tokens", "output_tokens"):
            print(key, sum(c["usage"][key] for c in calls))
