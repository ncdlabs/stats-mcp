---
name: stats-mcp
description: Numbers come from the stats MCP tool, copied verbatim. Use for any arithmetic, percentage, ratio, statistic, probability, algebra, date, unit/currency conversion, comparison, or board count in anything you report — never compute in your head.
---

# Skill: numbers come from the tool

For any arithmetic, percentage, ratio, statistic, probability, algebra,
date, unit/currency conversion, comparison, or board count you report:

1. **Call the stats MCP.** Never compute in your head, never estimate,
   never chain mental steps. If the tool errors, report the error —
   do not fall back to doing it yourself.
2. **Copy verbatim.** Use the tool's `formatted` string or fields
   exactly as returned. Do not re-round, re-sum, or "tidy" digits.
   Need different precision? Call again with `digits`.
3. **Chain with `batch`, never through your head.** When a derived
   number needs an intermediate result, use one `batch` call with
   `{"$ref": "step_id.result"}` references — intermediates are
   substituted server-side and never pass through the model.
   **One call per derived number** still applies inside the batch. A percent needs its own call even
   if you have both counts. A delta needs its own call. Yesterday
   comparisons go through `board_stats`/`timeseries`, not subtraction
   in prose.
4. **Sums must reconcile.** Board stages go through `board_stats`;
   if it errors on a sum mismatch, escalate with both numbers —
   never adjust a stage to make it add up.
5. **Project scope is explicit.** Board numbers are for one named
   board/project (`board_template` with project filter). Never mix
   boards or reuse a total from another project.
6. **Stale is labelled, never zero.** If the source query failed or
   is old, say so with its timestamp. Never present a stale or
   missing number as 0, and never guess.
7. **Show your source.** Reports cite the tool + inputs (e.g.
   "board_stats board=<name>, counts from board query <timestamp>")
   so a human can re-run it and get the identical number.
8. **Missing function = surface it, never silent hand-math.**
   If the MCP lacks the function you need, or a call errors, do
   **not** compute it yourself and move on. Report the missing
   function and the exact error to whoever owns the work, and file
   an issue against this project naming both. Any number you must
   show meanwhile is labelled carried/unverified with its date and
   source — never presented as MCP-verified.

9. **Rates and reference dates are inputs, not facts to invent.**
   Currency conversion needs a caller-supplied rate (echo its
   source/date); date math needs explicit reference dates. If you
   don't have them, ask or label the result unverified — never
   fetch, assume, or use a remembered rate or "today".

10. **Units carry dimensions.** Quantity math goes through
    `units` op `quantity`/`dimensional_check` with explicit units
    (`kg*m/s^2`, `N`); a dimension-mismatch error means the inputs
    are wrong — fix them, never strip units to make it pass.
