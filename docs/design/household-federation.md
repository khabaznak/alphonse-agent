# Personal Alphonse and household federation

Design proposal · December 12, 2026 · [Decisions 010 and 011](../decisions.md#decision-010--personal-alphonse-and-optional-household-membership)

A person can ask their daughter to call about a letter without sending the
letter. The daughter can accept from another household. Both people should
know whether a call is still needed. This is the smallest useful example of
federation here. Independent installations cooperate by exchanging the few
records their people have authorized.

The [client synchronization design](client-synchronization.md) applies
Decision 012 to personal devices, household commitments and requests across
homes. It describes how a client recovers after missing an update and what
it can show while the record owner is offline.

**Today** the [conversation processor](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py)
checks owner claims. [Desktop IPC](../../alphonse/agent_v2/ipc.py) relies on
the local OS account. The [household overview](../../alphonse/agent_v2/household.py)
already limits shared project visibility by membership. None of these
establishes remote member identity. The design below describes future work.

## Who owns what

| Responsibility | Authority | Example |
| --- | --- | --- |
| Personal Alphonse | Acts for one person using the common harness and their authorized resources | Looks at a private appointment and offers Friday evening |
| Companion | Uses capabilities granted to a particular device | Shows a reminder on arrival and returns a response |
| Household administrator | Manages membership, roles and shared resources | Approves a new device for a member |
| Household host | Enforces access and keeps the shared record available | Records one accepted pickup when two people volunteer |
| Task coordinator | Pursues a particular shared outcome within a delegation | Follows up when a driver cancels |

One Desktop installation could host the household while serving its owner.
The host could later move to an always-on computer without transferring
administrative authority or personal memory. Multiple people could administer
the household. Running the service needs no model. If a family eventually
delegates ongoing judgment to a dedicated assistant, use the same harness
with its own limited authority.

## What crosses a boundary

| Keep personal by default | Share for a specific purpose and audience |
| --- | --- |
| Calendar, correspondence and reasons for declining | Available times or acceptance of a ride |
| Location history, coordinates and arrival conditions | A chore update, or an arrival if separately authorized |
| Conversations, drafts, raw recordings and personal memory | A chosen recipe, story or document |
| Account credentials, device keys and execution checkpoints | Permission to request a defined operation and its verified result |

Shared records need a source, an audience and a way to correct or withdraw
them. Keep the shared history of decisions intelligible when someone leaves.
Explain what copies other people may already hold. Define retention, export,
deletion and recovery before storing real family history.

Local storage and local inference are separate choices. The current
[inference settings](../../alphonse/agent_v2/inference_settings.py) use the
Codex provider. Document what reaches inference, relay and notification
providers before claiming that any interaction stays entirely on a device.
A household role cannot by itself isolate private files from an administrator
of the underlying operating system. Offer separate personal hosts where
that distinction matters.

## Joining, helping across homes and leaving

1. Start with a personal installation. Create or join a household only when
   someone wants to share. A person can use several devices and can have
   different roles in different households.
2. For a pairing trial, issue a short-lived single-use invitation. Verify the
   new device on a trusted device and bind it to the intended member. Keep
   the household administrator's reusable credentials off the joining device.
3. Check the current member, device, permission, resource and audience on
   each operation, including delayed actions and delivery. A remote request
   cannot borrow the Desktop owner's local credentials, shell or tools.
4. Allow a person to name a contact in another home for a specific purpose.
   Calling, receiving a reminder, helping with a computer and reading a
   document are separate grants. A relationship with one relative confers
   no access to that relative's other contacts or households.
5. Support revoking a device without removing the person. On departure,
   stop new access and recheck queued requests. Resolve outstanding shared
   duties explicitly. A separately authorized relationship can continue.
   Personal history travels with its owner.

## Shared work and communication

Start with a service API over a host-local store. SQLite is a candidate.
Keep personal queues and databases private. An incoming request carries
the sender's intent. The recipient's Alphonse checks authority and decides
how to respond. Receiving a request does not commit its recipient.

Keep one authoritative record per shared commitment. A notification points
to that record. The household host owns the record for a shared chore.
For the first cross-home trial, the sender's installation owns the callback
request and lets the named recipient read and answer just that request.
Neither party has to join the other's household. If the sender is offline,
the recipient can queue an answer and see that confirmation is pending.

Give an update a stable identity so a reconnect can recover
a lost response without repeating an effect. Check the current version when
accepting a claim. Report a conflicting acceptance to the other volunteer.
An offline device may record a pending change locally. It should show that
the change is pending until the host confirms it.

For a request to contact someone, distinguish the evidence carefully.

| Evidence available | What the person can rely on |
| --- | --- |
| Stored on this device | The request is waiting to be sent |
| Accepted by a service | The service accepted the request |
| Destination device confirmed receipt | The request reached that device |
| A person replied | What they actually said, including a decline |
| A person agreed to call | Someone has taken responsibility for calling |
| An independently observed call or participant report | What happened, with the source of that claim |

Some channels skip stages or provide no receipt. Preserve uncertainty.
If contact fails or nobody replies, explain the gap promptly and offer
available alternatives within the person's instructions. Never infer that
help is on the way. This capability is supplemental. It has no established
emergency response guarantees.

## Desktop and Android companion

Desktop is the place for sustained work, setup and administration. Design
the phone around conversation, future voice interaction, questions, quick
actions and optional sensors. Let the phone run an authorized local rule
without needing an active conversation or a second reasoning loop.

For an after-school chore, deliver the assignment in advance. The phone
can use a local arrival condition, show a reminder and queue the child's
response until connected. A phone entering a region is weak evidence of
a person's whereabouts and says nothing about whether the dogs were fed.
Offer a time-based alternative if the person wants one. Make sensor use
visible, optional and reversible.

For the trial, allow an offline prompt only for a person who opted into
local reminders, with a saved expiry at the end of that occurrence's
agreed window. Check local permission and cancellation first. A phone
cannot know about a cancellation made elsewhere while disconnected.
Show the reminder as last known, without claiming the chore is still due.
If current confirmation is required, wait for reconnection. Recheck the
assignment and sharing permissions before publishing any queued response.
Discard stale prompts on reconnect and explain any conflicting update.

### Choices to test

- **Transport.** Try [iroh on Android](https://docs.iroh.computer/languages/kotlin)
  with the [Python daemon](https://docs.iroh.computer/languages/python).
  Check pairing, direct and relayed traffic, reconnects, key recovery and
  [production relay options](https://docs.iroh.computer/add-a-relay).
  [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve)
  remains an alternative for a private web pilot. Keep transport choices
  outside the agent loop.
- **Client.** Prototype Kotlin and Compose first. Compare React Native or
  Tauri mobile if sharing UI code justifies the native integration work.
  Test on real phones with the screen locked, battery restrictions, a reboot
  and withdrawn permissions. [Android geofences](https://developer.android.com/develop/sensors-and-location/location/geofencing)
  can be late or missed. Avoid relying on a permanent background socket.
- **Delivery.** Compare local notifications, reconnecting to fetch pending
  records and optional push. Minimize lock-screen and provider content.
  Measure missed alerts, delays, duplicates and setup effort.
- **Trust and recovery.** Decide how to replace lost keys, transfer hosting,
  restore backups, handle incompatible versions and protect private data on
  shared computers. Test these choices with disposable identities first.

## First rehearsal

Start with [a request to call across homes](../agent-loop/dojo-independent-living.md#2-ask-a-relative-to-call).
Two personal installations, a shared service and a simulated contact channel
are enough to test selective disclosure, delayed replies and revocation.
Then exercise competing pickup offers and a local chore reminder. Only
claim coverage for the paths actually observed.
