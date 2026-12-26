# Recovering an earlier conversation turn

First implementation pass for #472, based on `8c1e587d` with concurrent
milestone 19 work. The controls used disposable SQLite histories and scripted
model decisions. No household messages, live providers or installed clients
were used.

## Scope and evidence

The existing automatic window covers at most 16 messages and about 6,000
serialized characters from this owner, project and channel before the
current request. On a switch from Telegram to Desktop, the last visible
Desktop topic can be unrelated. A message just outside the window used to
leave only an omission flag. A model without a good search term could not
address that message directly.

The revised window keeps a single source ID for the immediately preceding
omitted message. It comes from the same scoped read, expires with the view,
and carries no body or authority. A direct read still needs the normal
current access and delivery checks. The locator is omitted for scheduled
workers and when a connection check narrows the window. No other channel's
IDs, message counts or text are added to the automatic window. Authorized
search remains available to find a different or older topic. The model can
also ask which activity the owner meant.

In the disposable owner worker, two Spanish follow-ups recovered the hidden
message through its locator, once after 16 intervening turns and once after
four long Unicode turns. A third case deleted the original after selection
and Desktop pickup withheld the draft. Another case supplied an unrelated
Desktop topic and a Telegram message in the same owner's history. The
initial prompt had no Telegram message or locator. A scripted search using
the topic in the new request retrieved the owner's note and excluded the
other owner's matching note. These tests exercise the owner worker and draft
handoff with the socket disabled. The existing timeline, long plan and
source withdrawal fixtures also exercise local Desktop IPC.

## Decision 005 and costs

The change retains the existing window size and introduces no new call
limit. The first completed search retains its combined timeline. When
several searches share the same projection, recent rows link to the
mandatory goal by ID. This avoids repeating the same text while retaining
speaker, ordering, clipping flags and all original search observations.
Only recent rows actually included in the current goal can be linked.

The four-search Unicode fixture initially failed its 65,536-byte regression
guard at 66,857 bytes. The revised final request was 57,516 bytes with the
same five Planner calls and one Study call. These are serialized prompt
bytes from two local runs. They do not establish a provider ceiling, token
savings or live latency. The scripted usage figures do not estimate billing.

## Verification

Run with a disposable home and a short temporary path that permits local
Unix sockets.

```sh
.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_owner_recent_conversation.py tests/test_owner_context_timeline.py \
  tests/test_dojo_context_commitment.py tests/test_owner_source_boundary.py \
  tests/test_owner_search_bounds.py tests/test_dojo_owner_context_limits.py
```

The first sandbox run blocked ten local socket binds. After allowing local
sockets the focused baseline passed 12 cases and exposed the Unicode
failure. An expanded run passed 52 of 53 and exposed an older expectation
for a compacted search page. Since `bb5d4f8f`, open pages retain their
highest-ranked hits and a cursor, while completed aggregates prioritize
later matches. Separate assertions now cover both policies. During fixture
development the shared path lookup, message-size setup and expected
withdrawal exception were corrected. The combined run passed 58 tests in
49.60 seconds.

## Still open

The first hidden turn can itself be unrelated. This pass does not identify
a plan automatically or infer permission to replay an earlier action. The
integrated rehearsal should compare actual first-answer accuracy after a
topicless switch, competing plans and an intentional topic change. Include
restart, channel revocation and an inaccessible conversation, measure
corrections, latency and model usage, and obtain independent Sensei and Flo
reviews before accepting the behavior.
