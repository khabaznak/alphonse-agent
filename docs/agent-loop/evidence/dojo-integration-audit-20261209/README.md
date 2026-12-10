# Integration audit Dojo, December 9, 2026

The Desktop socket delivered and acknowledged one Spanish report on
`c19679d4046450b3150fa2baf2ad3f21934d676e`. The saved assistant event matched the delivered
report. The Sensei and The Tester independently gave the candidate a PASS.
[Sensei review](sensei-c19679d4.md) · [Tester review](tester-c19679d4.md)

## Delivered report

```text
Auditoría de integraciones — 3 conexiones habilitadas
- Household sensors (fixture-sensors) — Amarillo. El estado operativo queda sin verificar. Usa una prueba autorizada de solo lectura si está disponible.
- Studio Calendar (google) — Rojo. Agenda de Calendar. Google rechazó la lectura porque Calendar MCP está desactivado. Actívalo en el proyecto configurado de Google Cloud y vuelve a comprobar la conexión.
- Synthetic Gmail (google) — Verde. Bandeja de entrada de Gmail. La lectura autorizada devolvió un resultado verificado. Se comprobó a las 2026-12-10 03:56 UTC.
```

The owner worker used disposable SQLite with 2,600 Conversation events and
320 historical checkpoints. Gmail, Calendar, OAuth and the scripted MCP
endpoint used simulated transports. The model selected its route using
`gpt-6.1-terra` through the Codex subscription.
It completed 7 model calls in 61.975s
with 128,484 input tokens and 1,842 output tokens reported.
Monetary charges are unknown. It made one Gmail read and one
Calendar read. Credential contents remained unchanged and tested private
markers were absent. The fixture exercised the normal local Desktop socket
and persisted its acknowledgement. Installed Desktop rendering, household
provider health and human receipt remain outside this exercise.
[Model-selected receipt](model-c19679d4.json)

## Scripted controls

- `mixed` (1.076s). Calendar rejects first. Gmail succeeds afterward.
- `revoke_inbox_at_delivery` (1.090s). Gmail evidence is withheld before pickup. Calendar remains red.
- `scope_changes_at_delivery` (1.035s). One connection enters scope and one leaves before pickup.
- `history_changes_after_inventory_choice` (1.439s). An unrelated Conversation entry disappears after inventory selection.
- `action_limit` (0.489s). The two-action limit preserves the Calendar finding and all unchecked rows.
- `allow_scope_addition_after_pickup` (1.067s). A new unrelated connection cannot prevent acknowledgement of the report already shown.
- `mcp_read_unavailable` (1.583s). An approved MCP read times out. The four-row report still includes verified independent findings.

The regression suite reported `138 passed in 100.41s (0:01:40)`.
[Scripted receipts](scripted-controls.json)

## Earlier candidates

- `1b6b72eb` received HOLD after a model-selected Gmail request repeatedly
  included an argument reserved for a separate Settings check. Its partial
  report accounted for each connection and left Gmail unverified. The next
  candidate removed the inapplicable argument from the advertised probe.
  [Model receipt](model-1b6b72eb.json) · [Sensei review](sensei-1b6b72eb.md)
- `51d72055` delivered all three findings in the model-selected audit.
  Independent testing identified a separate failure to acknowledge the
  delivered report if an unrelated connection was added after pickup.
  [Model receipt](model-51d72055.json) · [Sensei review](sensei-51d72055.md)
- `99b75e33` rechecked the disclosed rows at acknowledgement, so additions
  after pickup preserved the report. Independent testing found that an
  unavailable MCP read still took the standalone failure-reply path.
  [Model receipt](model-99b75e33.json) · [Sensei review](sensei-99b75e33.md)
