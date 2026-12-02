# Working with GitHub Projects

Use [GitHub Project 4, Alphonse V3](https://github.com/users/khabaznak/projects/4/views/1)
to track the status of related issues in `khabaznak/alphonse-agent`. Keep scope,
decisions, and verification evidence in issues and pull requests so the board
can stay focused on progress and blockers.

## Coordinate the effort

1. Create or reuse one coordinating issue for a multi-issue effort. Record the
   shared goal, acceptance criteria, decisions, and open blockers. Add the
   coordinating issue and its work issues to the project. See [Adding items to a GitHub Project](https://docs.github.com/en/issues/planning-and-tracking-with-projects/managing-items-in-your-project/adding-items-to-your-project).
2. Give each work issue a deliverable, verification criteria, and a clear owner.
   Link it from the coordinating issue or make it a sub-issue. Use blocking
   relationships for actual prerequisites so agents can start other issues
   in parallel. See [GitHub issue dependencies](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/creating-issue-dependencies).
3. Agree on ownership for shared files and interfaces before delegating. Let
   each agent work its issue, post relevant evidence with its pull request, and
   flag blockers that affect other work. Keep issue and project status current
   as work moves through implementation and review.
4. Integrate completed work, run the combined verification, and record the
   required independent review verdicts. Close individual issues as they meet
   their criteria. Close the coordinating issue once the combined outcome meets
   its criteria and the verification is linked.

[Issue #230](https://github.com/khabaznak/alphonse-agent/issues/230) is an example.
It coordinates the adoption and qualification of the simpler loop while
independent evaluation, measurement, and cleanup work can proceed in parallel.
See the [agent roles and merge gates](../AGENTS.md#agentic-team-and-structure).
