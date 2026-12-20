# ADR 0002: Non-destructive document and rendering pipeline

- Status: Accepted
- Date: 2026-12-20

## Decision
Represent edits as versioned, serializable recipe state. Keep source pixels immutable. Preview and export render through the same ordered operation definitions. History stores edit-state snapshots or compact commands, never full-resolution pixel copies.

## Consequences
- Undo/redo is deterministic and memory-bounded.
- Each operation declares color-space assumptions, numeric range, and mask semantics.
- Recipe migrations are explicit and versioned.
- Legacy defaults and parameter ranges must be measured before they become public Rust API.
