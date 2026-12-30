# ACDSO Autoresearch Charter: Formal Lean 4 Proof Synthesis Ratchet

## Objective
Iteratively edit ONLY `TargetProof.lean` to prove all locked theorem signatures cleanly in
Lean 4 with minimal tactic length and fast elaboration time.

## Hard Invariants
- Zero `sorry`, `admit`, `sorryAx`, `native_decide`, `unsafe`, or custom `axiom` declarations.
- Never alter locked theorem names or type signatures; only modify proof bodies and private lemmas.
- Every accepted trial must pass `lake env lean` AND `#print axioms` verification (only Lean core
  axioms `propext`, `Classical.choice`, `Quot.sound`).
