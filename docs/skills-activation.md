# How an owner conversation uses skills

The [starter library](household-starter-skills.md) and installed household
packages are available without an active project. Discovery, loading
instructions and performing an action each require different evidence.

## Discovery and activation

- [`native.skill_catalog`](../alphonse/agent_v2/core/tools/registry/native/skill_catalog.py)
  lists authorized names, IDs and descriptions for the current actor. Invalid
  packages make a complete inventory unavailable. The catalog does not choose
  a skill or run its code.
- [`native.owner_named_skill`](../alphonse/agent_v2/core/intelligence/simple_loop/owner_named_skill.py)
  reads a specific authorized package after a request to use its exact name.
  The model judges intent in the original language, accounting for corrections,
  conditions and refusals. The host checks the literal identifier and current
  authority. “What does meals-groceries do?” mentions the identifier without
  asking Alphonse to apply it.
  The lookup checks matching directory names in both roots and reads the
  requested package only. An unrelated broken package can prevent a full
  inventory while leaving this lookup usable. Ambiguous names and invalid
  household overrides make the target unavailable. Administrators can inspect
  package diagnostics in Settings and repair the affected directory.
- For “Use meals-groceries and family-coordination”, the
  [owner processor](../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py)
  tracks each lookup independently. Only a verified activation supports a
  claim that Alphonse used that skill. If one is unavailable, explain the gap
  and use the remaining authorized evidence where helpful.
- A successful read supplies the complete instructions, a local revision
  fingerprint and `execution_available: false`. The loader refuses oversized
  instructions instead of clipping them. Seeing an answer about the topic
  alone cannot establish that the model read the skill.

## Revision and access boundaries

The host checks the current actor, cancellation, visibility and revision when
reading and revalidating instructions. A retained observation cannot authorize
a changed package. Household customization takes precedence over bundled
defaults. Keep private household data and credentials outside shared packages.
Inaccessible legacy resources stored in a package can prevent exposing it.

The [local fingerprint](../alphonse/agent_v2/skill_resources.py) includes
instructions, metadata and reusable file identities. Touching or replacing a
file can invalidate it. Use the [management revision](skill-maintenance.md)
for package content comparisons.

## On-demand inspection

Loading named guidance does not load linked references or authorize script
execution, publication or access to an account. A Desktop administrator can
inspect package files through **Settings → Skills & appearances → Manage
packages**. Before proposing an operation, check for an available capability
and the intended member's permission. Report missing prerequisites and verify
any effect separately.

The [earlier V3 activation design](https://github.com/khabaznak/alphonse-agent/blob/88753ecc/docs/skills-activation.md)
described automatic relevance scoring, resource reads and a combined prompt
budget. The owner loop replaced that path. Do not infer current conversational
support from the historical design, the [package contract](standard-skills-contract.md)
or the presence of a tool in the broader registry.

## Verification

[Catalog tests](../tests/test_skill_catalog_observation.py) cover visibility
and inventory failures. [Named-skill tests](../tests/test_owner_named_skill.py)
exercise individual and combined requests, revocation, changed revisions,
recovery and cancellation. The [recorded multilingual exercise](agent-loop/evidence/prompt-alignment-20261212/skills.md)
used synthetic packages and real model decisions. Use a fresh Dojo run with
the actual packages to assess household outcomes.
