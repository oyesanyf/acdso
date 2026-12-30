/-
  LeanMLTests.KMeans
  Verification suite for LeanML.Unsupervised.Clustering.KMeans.
-/
import LeanML.Unsupervised.Clustering.KMeans

open LeanML.Unsupervised.Clustering.KMeans

#check @kmeansDistortion
#check @kmeans_distortion_nonneg
#check @kmeans_assign_step_nonincreasing
#check @kmeans_mstep_centroid_optimal
#check @kmeans_lloyd_iteration_monotone

example : kmeansDistortion [([1, 2], [1, 2]), ([3, 4], [3, 0])] = 16 := by decide
