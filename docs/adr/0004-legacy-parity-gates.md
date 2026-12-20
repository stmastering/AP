# ADR 0004: Behavioral parity gates migration

- Status: Accepted
- Date: 2026-12-20

## Decision
Treat the Python implementation as the behavioral reference. Port one capability at a time and retain the legacy path until golden tests demonstrate acceptable parity.

## Consequences
- Tests compare numeric outputs, masks, color, orientation, and exported artifacts.
- Tolerances are defined per operation and pixel format.
- Model assets and presets remain unchanged during foundation work.
- Performance is measured separately from correctness; faster output is not acceptable if quality regresses.
