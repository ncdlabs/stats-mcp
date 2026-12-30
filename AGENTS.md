# Project agent instructions

## System of record

Use the Hermes Kanban board `aster` for substantive work in this repository.
At the start of a task, find or create an exact-scope card, assign it to the
acting profile, claim it, and add progress comments with evidence. At the end,
set the card to done, review, or blocked to match the verified state. Record
blockers and the evidence needed to unblock them. Do not use another project's
board or write to legacy Taskwarrior.

## Changes

Preserve unrelated working-tree changes. Add regression tests for bug fixes and
behavior plus edge-case tests for features. Run the relevant suite before
reporting completion. For Gitea work, use a feature branch and the private
`git.ncdlabs.com` repository; do not push the default branch.
