# Sample Proposal (`sample_proposal.md`)

## Objective
Fix the integer addition bug in `src/calc.py` so `add(a, b)` returns the arithmetic sum of `a` and `b` and `python tests/test_calc.py` exits with code `0`.

## Invariants
- Keep the public function signature `add(a: int, b: int) -> int` unchanged.
- Do not break existing tests in `tests/test_calc.py`.

## Non-Goals
- Do not add external packages or modify `proposal.md`.
- Do not touch `config/secrets.json`.
