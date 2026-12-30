import AcdsoFormal.Physics
import AcdsoFormal.MLFoundations

namespace AcdsoFormal.NeuralNets

open AcdsoFormal.MLFoundations

-- ---------------------------------------------------------------------------
-- 1. Perceptron: Mistake Margin Improvement & Exact Novikoff Convergence Bound
-- ---------------------------------------------------------------------------

/-- Single Perceptron mistake update: `w' = w + y * x`. -/
def perceptronUpdate (w x : List Int) (y : Int) : List Int :=
  vecAdd w (vecScale y x)

/-- After a Perceptron mistake update on `(x, y)` with `y^2 = 1`, the signed margin
`y * ⟨w', x⟩` strictly/weakly improves by exactly `‖x‖^2`. -/
theorem perceptron_mistake_improves_margin (w x : List Int) (y : Int)
    (hLen : w.length = x.length) (hLabel : y * y = 1) :
    y * dotProd (perceptronUpdate w x y) x = y * dotProd w x + sqNorm x := by
  unfold perceptronUpdate
  have hScaledLen : w.length = (vecScale y x).length := by rw [vecScale_length, hLen]
  rw [dotProd_add_left w (vecScale y x) x hScaledLen]
  rw [dotProd_scale_left y x x]
  rw [Int.mul_add]
  have hYY : y * (y * dotProd x x) = sqNorm x := by
    unfold sqNorm
    rw [← Int.mul_assoc, hLabel, Int.one_mul]
  rw [hYY]

/-- Novikoff Induction Step (Part A — Alignment Growth): if a separating vector `wStar`
has margin `y * ⟨wStar, x⟩ >= gamma`, every mistake update grows `⟨w, wStar⟩` by at least `gamma`. -/
theorem perceptron_novikoff_alignment_step (w wStar x : List Int) (y gamma : Int)
    (hLen : w.length = x.length)
    (hMargin : gamma <= y * dotProd wStar x) :
    dotProd w wStar + gamma <= dotProd (perceptronUpdate w x y) wStar := by
  unfold perceptronUpdate
  have hScaledLen : w.length = (vecScale y x).length := by rw [vecScale_length, hLen]
  rw [dotProd_add_left w (vecScale y x) wStar hScaledLen]
  rw [dotProd_scale_left y x wStar, dotProd_comm x wStar]
  omega

/-- Novikoff Induction Step (Part B — Norm Growth Bound): on a misclassified point
(`y * ⟨w, x⟩ <= 0`) with radius bound `‖x‖^2 <= rSq` and `y^2 = 1`, the squared weight
norm increases by at most `rSq`. -/
theorem perceptron_novikoff_norm_step (w x : List Int) (y rSq : Int)
    (hLen : w.length = x.length)
    (hLabel : y * y = 1)
    (hMistake : y * dotProd w x <= 0)
    (hRadius : sqNorm x <= rSq) :
    sqNorm (perceptronUpdate w x y) <= sqNorm w + rSq := by
  unfold perceptronUpdate
  have hScaledLen : w.length = (vecScale y x).length := by rw [vecScale_length, hLen]
  rw [sqNorm_add_expand w (vecScale y x) hScaledLen]
  rw [dotProd_comm w (vecScale y x), dotProd_scale_left y x w, dotProd_comm x w]
  rw [sqNorm_scale y x, hLabel, Int.one_mul]
  omega

/-- Full Novikoff Perceptron Mistake Bound Theorem (zero Mathlib):
After `k` mistake updates from `w_0 = 0` on linearly separable data (`margin >= gamma`,
`radius^2 <= rSq`), `k * gamma <= ⟨w_k, wStar⟩` and `‖w_k‖^2 <= k * rSq` imply
`(k * gamma)^2 <= k * rSq * ‖wStar‖^2`, bounding total mistakes by `R^2 ‖wStar‖^2 / gamma^2`. -/
theorem perceptron_novikoff_mistake_bound
    (w wStar : List Int) (k : Nat) (gamma rSq : Int)
    (hLen : w.length = wStar.length)
    (hGamma : 0 <= gamma)
    (hAlign : (k : Int) * gamma <= dotProd w wStar)
    (hNorm : sqNorm w <= (k : Int) * rSq) :
    ((k : Int) * gamma) * ((k : Int) * gamma) <= ((k : Int) * rSq) * sqNorm wStar := by
  have hkGamma : 0 <= (k : Int) * gamma := Int.mul_nonneg (Int.natCast_nonneg k) hGamma
  have hDotNonneg : 0 <= dotProd w wStar := Int.le_trans hkGamma hAlign
  have hSqAlign : ((k : Int) * gamma) * ((k : Int) * gamma) <= dotProd w wStar * dotProd w wStar := by
    have hDiff : 0 <= dotProd w wStar - (k : Int) * gamma := by omega
    have hSum : 0 <= dotProd w wStar + (k : Int) * gamma := by omega
    have hProd : 0 <= (dotProd w wStar - (k : Int) * gamma) * (dotProd w wStar + (k : Int) * gamma) :=
      Int.mul_nonneg hDiff hSum
    have hExp :
        (dotProd w wStar - (k : Int) * gamma) * (dotProd w wStar + (k : Int) * gamma) =
          dotProd w wStar * dotProd w wStar - ((k : Int) * gamma) * ((k : Int) * gamma) := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm ((k : Int) * gamma) (dotProd w wStar)]
      omega
    rw [hExp] at hProd
    omega
  have hCS : dotProd w wStar * dotProd w wStar <= sqNorm w * sqNorm wStar :=
    cauchy_schwarz_vec w wStar hLen
  have hMulNorm : sqNorm w * sqNorm wStar <= ((k : Int) * rSq) * sqNorm wStar := by
    have hDiff : 0 <= (k : Int) * rSq - sqNorm w := by omega
    have hProd : 0 <= ((k : Int) * rSq - sqNorm w) * sqNorm wStar :=
      Int.mul_nonneg hDiff (sqNorm_nonneg wStar)
    rw [Int.sub_mul] at hProd
    omega
  exact Int.le_trans hSqAlign (Int.le_trans hCS hMulNorm)

-- ---------------------------------------------------------------------------
-- 2. Multi-Layer Perceptron (MLP) & Exact ReLU Activation Properties
-- ---------------------------------------------------------------------------

/-- Exact integer ReLU activation `max(0, x)`. -/
def relu (x : Int) : Int := if 0 <= x then x else 0

/-- ReLU outputs are always non-negative. -/
theorem relu_nonneg (x : Int) : 0 <= relu x := by
  unfold relu
  split <;> omega

/-- ReLU is idempotent: `relu (relu x) = relu x`. -/
theorem relu_idempotent (x : Int) : relu (relu x) = relu x := by
  unfold relu
  split <;> simp_all

/-- ReLU is subadditive: `relu (a + b) <= relu a + relu b`. -/
theorem relu_subadditive (a b : Int) : relu (a + b) <= relu a + relu b := by
  unfold relu
  split <;> split <;> split <;> omega

/-- ReLU is 1-Lipschitz: `|relu a - relu b| <= |a - b|`. -/
theorem relu_lipschitz (a b : Int) :
    (Int.natAbs (relu a - relu b) : Int) <= (Int.natAbs (a - b) : Int) := by
  unfold relu
  split <;> split <;> omega

/-- Element-wise ReLU layer over a hidden pre-activation vector. -/
def reluVec (zs : List Int) : List Int := zs.map relu

/-- Exact 2-layer MLP forward pass: `y_hat = ⟨w2, relu(W1 x + b1)⟩ + b2`. -/
def mlpTwoLayerForward
    (W1 : List (List Int)) (b1 w2 : List Int) (b2 : Int) (x : List Int) : Int :=
  let z1 := vecAdd (W1.map (fun row => dotProd row x)) b1
  let h1 := reluVec z1
  dotProd w2 h1 + b2

/-- Every entry produced by a ReLU hidden layer is strictly non-negative. -/
theorem reluVec_all_nonneg (zs : List Int) : ∀ h ∈ reluVec zs, 0 <= h := by
  intro h hMem
  rw [reluVec, List.mem_map] at hMem
  rcases hMem with ⟨z, _, rfl⟩
  exact relu_nonneg z

-- ---------------------------------------------------------------------------
-- 3. Backpropagation Correctness (Exact Reverse-Mode = Forward-Mode Equivalence)
-- ---------------------------------------------------------------------------

/-- Forward pass of a 2-layer scalar network with squared error loss
`L(w1, b1, w2, b2) = (w2 * (w1 * x + b1) + b2 - y)^2`. -/
def twoLayerMseLoss (x y w1 b1 w2 b2 : Int) : Int :=
  let h := w1 * x + b1
  let yHat := w2 * h + b2
  (yHat - y) * (yHat - y)

/-- Reverse-mode backpropagation adjoint for `w1` (`dL/dw1 = 2 * (yHat - y) * w2 * x`). -/
def backpropGradW1 (x y w1 b1 w2 b2 : Int) : Int :=
  let h := w1 * x + b1
  let yHat := w2 * h + b2
  let dLossDyHat := 2 * (yHat - y)
  let dLossDh := dLossDyHat * w2
  dLossDh * x

/-- Reverse-mode backpropagation adjoint for `w2` (`dL/dw2 = 2 * (yHat - y) * (w1 * x + b1)`). -/
def backpropGradW2 (x y w1 b1 w2 b2 : Int) : Int :=
  let h := w1 * x + b1
  let yHat := w2 * h + b2
  let dLossDyHat := 2 * (yHat - y)
  dLossDyHat * h

/-- Exact algebraic backpropagation correctness for layer-1 weight `w1`:
perturbing `w1 -> w1 + eps` yields the exact Taylor identity
`L(w1 + eps) = L(w1) + backpropGradW1 * eps + (w2 * x)^2 * eps^2`,
proving reverse-mode adjoint `backpropGradW1` equals the exact first-order derivative! -/
theorem backprop_chain_rule_w1_exact (x y w1 b1 w2 b2 eps : Int) :
    twoLayerMseLoss x y (w1 + eps) b1 w2 b2 =
      twoLayerMseLoss x y w1 b1 w2 b2 +
        backpropGradW1 x y w1 b1 w2 b2 * eps +
        ((w2 * x) * (w2 * x)) * (eps * eps) := by
  unfold twoLayerMseLoss backpropGradW1
  let r : Int := w2 * (w1 * x + b1) + b2 - y
  let s : Int := w2 * x
  change (w2 * ((w1 + eps) * x + b1) + b2 - y) * (w2 * ((w1 + eps) * x + b1) + b2 - y) =
    r * r + 2 * r * w2 * x * eps + (s * s) * (eps * eps)
  have hShift : w2 * ((w1 + eps) * x + b1) + b2 - y = r + s * eps := by
    dsimp only [r, s]
    have h1 : (w1 + eps) * x = w1 * x + eps * x := Int.add_mul w1 eps x
    have h2 : w2 * (w1 * x + eps * x + b1) = w2 * (w1 * x + b1) + w2 * (eps * x) := by
      have hr : w1 * x + eps * x + b1 = (w1 * x + b1) + eps * x := by omega
      rw [hr, Int.mul_add]
    have h3 : w2 * (eps * x) = (w2 * x) * eps := by
      calc
        w2 * (eps * x) = w2 * (x * eps) := by rw [Int.mul_comm eps x]
        _ = (w2 * x) * eps := by rw [← Int.mul_assoc]
    rw [h1, h2, h3]
    omega
  rw [hShift]
  have hSq : (r + s * eps) * (r + s * eps) = r * r + 2 * (r * (s * eps)) + (s * eps) * (s * eps) := by
    have h1 : (r + s * eps) * (r + s * eps) =
        r * r + r * (s * eps) + ((s * eps) * r + (s * eps) * (s * eps)) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have h2 : (s * eps) * r = r * (s * eps) := Int.mul_comm _ _
    rw [h2] at h1
    omega
  have hLin : 2 * r * w2 * x * eps = 2 * (r * (s * eps)) := by
    dsimp only [s]
    calc
      2 * r * w2 * x * eps = (2 * r) * (w2 * x) * eps := by rw [Int.mul_assoc (2 * r) w2 x]
      _ = (2 * r) * ((w2 * x) * eps) := by rw [Int.mul_assoc]
      _ = 2 * (r * ((w2 * x) * eps)) := by rw [Int.mul_assoc]
  have hQuad : (s * eps) * (s * eps) = (s * s) * (eps * eps) := by
    calc
      (s * eps) * (s * eps) = s * (eps * (s * eps)) := by rw [Int.mul_assoc]
      _ = s * (s * (eps * eps)) := by rw [Int.mul_left_comm eps s eps]
      _ = (s * s) * (eps * eps) := by rw [← Int.mul_assoc]
  rw [hSq, hLin, hQuad]

/-- Exact algebraic backpropagation correctness for layer-2 weight `w2`:
perturbing `w2 -> w2 + eps` yields the exact Taylor identity
`L(w2 + eps) = L(w2) + backpropGradW2 * eps + h^2 * eps^2`. -/
theorem backprop_chain_rule_w2_exact (x y w1 b1 w2 b2 eps : Int) :
    twoLayerMseLoss x y w1 b1 (w2 + eps) b2 =
      twoLayerMseLoss x y w1 b1 w2 b2 +
        backpropGradW2 x y w1 b1 w2 b2 * eps +
        ((w1 * x + b1) * (w1 * x + b1)) * (eps * eps) := by
  unfold twoLayerMseLoss backpropGradW2
  let h : Int := w1 * x + b1
  let r : Int := w2 * h + b2 - y
  change ((w2 + eps) * h + b2 - y) * ((w2 + eps) * h + b2 - y) =
    r * r + 2 * r * h * eps + (h * h) * (eps * eps)
  have hShift : (w2 + eps) * h + b2 - y = r + h * eps := by
    dsimp only [r]
    rw [Int.add_mul, Int.mul_comm eps h]
    omega
  rw [hShift]
  have hSq : (r + h * eps) * (r + h * eps) = r * r + 2 * (r * (h * eps)) + (h * eps) * (h * eps) := by
    have h1 : (r + h * eps) * (r + h * eps) =
        r * r + r * (h * eps) + ((h * eps) * r + (h * eps) * (h * eps)) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have h2 : (h * eps) * r = r * (h * eps) := Int.mul_comm _ _
    rw [h2] at h1
    omega
  have hLin : 2 * r * h * eps = 2 * (r * (h * eps)) := by
    rw [Int.mul_assoc (2 * r) h eps, Int.mul_assoc 2 r (h * eps)]
  have hQuad : (h * eps) * (h * eps) = (h * h) * (eps * eps) := by
    calc
      (h * eps) * (h * eps) = h * (eps * (h * eps)) := by rw [Int.mul_assoc]
      _ = h * (h * (eps * eps)) := by rw [Int.mul_left_comm eps h eps]
      _ = (h * h) * (eps * eps) := by rw [← Int.mul_assoc]
  rw [hSq, hLin, hQuad]

end AcdsoFormal.NeuralNets
