/-
  LeanML.Init
  Adapted from https://github.com/itsalissonsilva/lean-ml (Apache-2.0).
  Modified for ACDSO zero-Mathlib Lean 4 (v4.36.0): provides core finite-sample
  vector/scalar types and re-exports exact integer arithmetic foundations from AcdsoFormal.
-/
import AcdsoFormal.Physics
import AcdsoFormal.Optimization
import AcdsoFormal.MLFoundations

set_option autoImplicit false

namespace LeanML

/-- Exact integer feature/coordinate vector for finite-dimensional ML formalization. -/
abbrev SampleVec := List Int

/-- Exact design matrix represented as a list of row feature vectors. -/
abbrev DesignMatrix := List SampleVec

/-- Exact scalar `(x, y)` training sample pair. -/
abbrev ScalarPair := Int × Int

end LeanML
