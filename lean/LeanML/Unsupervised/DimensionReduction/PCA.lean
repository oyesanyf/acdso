/-
  LeanML.Unsupervised.DimensionReduction.PCA
  ACDSO completion of the formerly `(TBD)` Principal Component Analysis module in
  `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Unsupervised.Basic
import AcdsoFormal.Unsupervised

set_option autoImplicit false

namespace LeanML.Unsupervised.DimensionReduction.PCA

/-- Empirical projected variance `sum_i ⟨v, x_i⟩^2`. -/
def pcaProjectedVar (X : DesignMatrix) (v : SampleVec) : Int :=
  AcdsoFormal.Unsupervised.pcaProjectedVar X v

/-- Empirical Gram bilinear form `u^T (X^T X) v = sum_i ⟨u, x_i⟩ ⟨v, x_i⟩`. -/
def pcaGramBilinear (X : DesignMatrix) (u v : SampleVec) : Int :=
  AcdsoFormal.Unsupervised.pcaGramBilinear X u v

/-- Weighted spectral variance `sum_k lam_k * c_k^2`. -/
def spectralVariance (spectrum : List ScalarPair) : Int :=
  AcdsoFormal.Unsupervised.spectralVariance spectrum

/-- Squared eigenbasis coordinate norm `sum_k c_k^2`. -/
def spectralCoordNormSq (spectrum : List ScalarPair) : Int :=
  AcdsoFormal.Unsupervised.spectralCoordNormSq spectrum

theorem pca_projected_variance_nonneg (X : DesignMatrix) (v : SampleVec) :
    0 <= pcaProjectedVar X v :=
  AcdsoFormal.Unsupervised.pca_projected_variance_nonneg X v

theorem pca_gram_symm (X : DesignMatrix) (u v : SampleVec) :
    pcaGramBilinear X u v = pcaGramBilinear X v u :=
  AcdsoFormal.Unsupervised.pca_gram_symm X u v

theorem pca_gram_psd (X : DesignMatrix) (v : SampleVec) :
    pcaGramBilinear X v v = pcaProjectedVar X v ∧ 0 <= pcaGramBilinear X v v :=
  AcdsoFormal.Unsupervised.pca_gram_psd X v

/-- Top-eigenvector Rayleigh quotient upper bound proving maximal explained variance. -/
theorem pca_rayleigh_upper_bound (lamMax : Int) (spectrum : List ScalarPair)
    (hBound : ∀ pair ∈ spectrum, pair.1 <= lamMax) :
    spectralVariance spectrum <= lamMax * spectralCoordNormSq spectrum :=
  AcdsoFormal.Unsupervised.pca_rayleigh_upper_bound lamMax spectrum hBound

end LeanML.Unsupervised.DimensionReduction.PCA
