# #426 · Private Telegram reminder delivery

On December 17, 2026 UTC the [HTTP rehearsal](../../../../../tests/test_dojo_telegram_reminder_delivery.py)
used a disposable owner database and a synthetic Telegram service bound to an
ephemeral loopback port. The real owner daemon polled through its normal
Telegram client. The fixture substituted a local HTTP destination and fake
credentials, disabled external IPC and advanced a controlled scheduler clock
from one microsecond before the deadline to the deadline. No real Telegram
account or household data was accessed. Base revision 811324c0, with
[these source and test hashes](hashes.txt).

## Outcome

A synthetic owner asked “Recuérdame en cinco minutos que riegue las plantas.”
The group copy was held without its content. Only the authorized private chat
created a one-time reminder. The test evaluated receipt handling using scripted
decisions. It did not evaluate the wording of the confirmation or exercise a
real model. Each case used two scripted responses. In the success case a
third unrelated model request was blocked across the due boundary. The
reminder needed no inference at dispatch. No billed model calls.

[Before the fix](before.txt), the owner ledger accepted three false receipts.
Flo identified a second failure mode. Before the parsing correction, [five
additional cases](before-wire.txt) accepted a receipt after the client
discarded an invalid byte, silently replaced a duplicate JSON field, or
accepted a non-finite value. The owner client now requires an intact UTF-8
response, unique JSON keys throughout, finite numbers and valid Unicode.

[The final records](receipts.json) compare the actual HTTP requests at the
simulated receiver with the reply, durable ledger, scheduled history and agenda.

| Simulated receiver | Durable outcome |
| --- | --- |
| Matching private chat and positive integer ID | One reminder POST while inference was blocked. Receipt 201, completed schedule and matching history. |
| Connection closed after receiving POST | One attempt, unconfirmed after restart. |
| Provider declined in response body | One attempt, no acceptance claim. |
| Access revoked before due | No reminder POST and no receipt. |
| Reply named a different chat | One attempt, unconfirmed after restart. |
| Message ID was boolean | One attempt, unconfirmed after restart. |
| Success flag was the string “false” | One attempt, unconfirmed after restart. |
| Invalid UTF-8 separating digits in the chat ID | One attempt, unconfirmed after restart. |
| Duplicate success, result or nested chat ID keys | Three separate cases, one attempt each, unconfirmed after restart. |
| NaN, numeric overflow or an unpaired surrogate | Three separate cases, one attempt each, unconfirmed after restart. |

For malformed responses, `bytes_hex` preserves the exact provider bytes,
including duplicate keys that could disappear in a conventional JSON log.

Every ambiguous case retained an owner recovery item and no scheduled reply
in history. A repeated scan did not resend. The owner listener opts into
strict private receipts for both text and document replies. Shared clients
retain their existing behavior. Four direct checks cover ordinary private,
group, supergroup and named-channel destinations. Eight checks exercise
invalid owner receipts. Fourteen additional checks send each ambiguous
response through both the text and multipart document paths. Including
the fourteen loopback cases, 40 focused checks passed in 10.87 seconds.
The wider regression run included those cases and passed 165 checks in
63.19 seconds. Its selector excluded 69 unrelated cases.

The first sandbox run could not bind a socket. An authorized loopback rerun
exposed missing agenda stores in the initial fixture. Supplying the project
and schedule stores allowed the before and after comparisons. The final
fixture also checks held group messages and captures the simulated response.

Run from the repository root with permission to bind an ephemeral local port.

```sh
shasum -a 256 -c docs/agent-loop/evidence/skills-419-final/telegram/hashes.txt
.venv/bin/python -m pytest -q -s tests/test_dojo_telegram_reminder_delivery.py
.venv/bin/python -m pytest -q tests/test_*telegram*.py tests/test_owner_conversational_reminder.py -k 'telegram or no_receipt_can_only_explain'
```

The deadline is simulated. These records cannot establish live Telegram
availability, actual network timing, human receipt or completion of the chore.
A live trial would require explicit approval for an isolated bot and private
destination, with the owner binding and chat allowlist enabled.
