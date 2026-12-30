## What

<!-- One or two sentences. Link the issue if there is one. -->

## Why

<!-- The problem this solves. For new math/physics: cite the authoritative source (CODATA, IAU, NIST, textbook). -->

## Tests

- [ ] `python -m unittest discover -p 'test_*.py'` passes
- [ ] New/changed calculations have tests with independently known expected values
- [ ] Tool descriptions updated, including the `Example:` call (executed by `test_examples.py`)
- [ ] CHANGELOG.md updated
- [ ] No new runtime dependencies in the core (stdlib only; `symbolic` extra excepted)
- [ ] No RNG, clock, or network in the compute core; approximations/constants labelled
