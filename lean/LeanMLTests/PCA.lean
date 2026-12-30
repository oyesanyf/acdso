/-
  LeanMLTests.PCA
  Verification suite for LeanML.Unsupervised.DimensionReduction.PCA.
-/
import LeanML.Unsupervised.DimensionReduction.PCA

open LeanML.Unsupervised.DimensionReduction.PCA

#check @pcaProjectedVar
#check @pcaGramBilinear
#check @spectralVariance
#check @spectralCoordNormSq
#check @pca_projected_variance_nonneg
#check @pca_gram_symm
#check @pca_gram_psd
#check @pca_rayleigh_upper_bound

example : pcaProjectedVar [[1, 2], [3, -1]] [1, 0] = 10 := by decide
example : pcaGramBilinear [[1, 2], [3, -1]] [1, 0] [0, 1] =
    pcaGramBilinear [[1, 2], [3, -1]] [0, 1] [1, 0] :=
  pca_gram_symm [[1, 2], [3, -1]] [1, 0] [0, 1]
