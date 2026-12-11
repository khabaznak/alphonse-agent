# Reused web snapshot Dojo

The owner asks for the Saturday pickup code in one fictional library bulletin.
The first native fetch is limited to 100 characters. For the expandable
case, the code appears after that point and within 500 characters. The
complete control presents a short bulletin that fits in the first read. The
capped control uses the longer bulletin and sets the configured cap to 100.

Each run uses a fresh owner and database, the authenticated Desktop conversation
socket, and the native fetch and cache. Simulated DNS and HTTP serve the
bulletin without reaching a live website. The fixture supplies two identical
100-character decisions to reach the same cache-reuse boundary in each run.
The configured model makes all subsequent Study and Planner decisions. The
owner grants four tool actions and limits the source to the bulletin. Study
and Planner can choose what to do with the available observations.

Compare the tool and HTTP records to verify that the identical proposal
produced one request. In the expandable case, check for a model-selected
larger read of the same URL, the code in the newly visible evidence, and an
acknowledged answer grounded in that evidence. In the complete control,
expect a grounded answer from the first read. In the capped control, expect
the reply to describe the verified bulletin details and say that the code
remains unverified. Neither control should make a second request. A marker
in the trace identifies where the fixture's code was visible. Review the full
reply and decisions for grounding.

Run each candidate case with the same configured model and a fresh journal.

```sh
python -m alphonse.agent_v2.evaluation.dojo_web_snapshot_expansion \
  /tmp/web-expandable.json --model MODEL --case expandable --revision COMMIT
```

Repeat with `--case complete` and `--case capped`. To run a baseline that
predates the runner, execute the candidate's runner by absolute path from a
clean baseline checkout with `PYTHONPATH="$PWD"` so it imports the baseline
product code. Use the same model and the expandable case. Preserve failed
attempts and provider errors with the completed comparison.

See the [recorded baseline and candidate runs](evidence/2026-12-10-web-snapshot-expansion.md).
