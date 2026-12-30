import AcdsoFormal.Pareto

namespace AcdsoFormal.Autoresearch

open AcdsoFormal.Pareto

/-- Full 5-bound resource, risk, and robustness budget specification for ACDSO Autoresearch.
Extends `AcdsoFormal.Pareto.BudgetSpec` (`maxTrainTime`, `maxPeakMem`, `maxLatency`) with
hard upper bounds on `riskPenalty` and `robustnessDrop`. -/
structure AutoresearchBudgetSpec where
  maxTrainTime : Int
  maxPeakMem : Int
  maxLatency : Int
  maxRiskPenalty : Int
  maxRobustnessDrop : Int
  deriving DecidableEq, Repr

/-- Project a 5-bound `AutoresearchBudgetSpec` onto the 3-bound `Pareto.BudgetSpec`. -/
def AutoresearchBudgetSpec.toBudgetSpec (b : AutoresearchBudgetSpec) : BudgetSpec :=
  { maxTrainTime := b.maxTrainTime
    maxPeakMem := b.maxPeakMem
    maxLatency := b.maxLatency }

/-- Propositional 5-bound feasibility predicate for an autoresearch trial candidate. -/
def ArFeasible (b : AutoresearchBudgetSpec) (c : CandidateMetric) : Prop :=
  Feasible b.toBudgetSpec c ∧
  0 <= c.riskPenalty ∧ c.riskPenalty <= b.maxRiskPenalty ∧
  0 <= c.robustnessDrop ∧ c.robustnessDrop <= b.maxRobustnessDrop

/-- Executable boolean feasibility check matching `ArFeasible`. -/
def arFeasibleBool (b : AutoresearchBudgetSpec) (c : CandidateMetric) : Bool :=
  feasibleBool b.toBudgetSpec c &&
  decide (0 <= c.riskPenalty) && decide (c.riskPenalty <= b.maxRiskPenalty) &&
  decide (0 <= c.robustnessDrop) && decide (c.robustnessDrop <= b.maxRobustnessDrop)

/-- Soundness and completeness of `arFeasibleBool` with respect to `ArFeasible`. -/
theorem arFeasibleBool_iff_ArFeasible (b : AutoresearchBudgetSpec) (c : CandidateMetric) :
    arFeasibleBool b c = true ↔ ArFeasible b c := by
  simp [arFeasibleBool, ArFeasible, feasibleBool_iff_Feasible,
    Bool.and_eq_true, decide_eq_true_eq, and_assoc]

/-- Any 5-bound autoresearch-feasible candidate automatically satisfies 3-bound `Pareto.Feasible`. -/
theorem arFeasible_implies_feasible (b : AutoresearchBudgetSpec) (c : CandidateMetric)
    (h : ArFeasible b c) : Feasible b.toBudgetSpec c :=
  h.1

/-- Trial disposition produced by an ACDSO Autoresearch ratchet step. -/
inductive TrialOutcome where
  | keep
  | discard
  | crash
  | timeout
  | policyViolation
  deriving DecidableEq, Repr

/-- Reflexivity of component-wise `WeaklyBetter`. -/
theorem weaklyBetter_refl (a : CandidateMetric) : WeaklyBetter a a := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

/-- Transitivity of component-wise `WeaklyBetter`. -/
theorem weaklyBetter_trans (a b c : CandidateMetric)
    (hab : WeaklyBetter a b) (hbc : WeaklyBetter b c) : WeaklyBetter a c := by
  rcases hab with ⟨hm1, ht1, hp1, hl1, hr1, hd1⟩
  rcases hbc with ⟨hm2, ht2, hp2, hl2, hr2, hd2⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

/-- Mixed transitivity: `Dominates a b` and `WeaklyBetter b c` implies `Dominates a c`. -/
theorem dominates_of_dominates_weaklyBetter (a b c : CandidateMetric)
    (hab : Dominates a b) (hbc : WeaklyBetter b c) : Dominates a c := by
  rcases hab with ⟨hwb, hStrict⟩
  rcases hwb with ⟨hm1, ht1, hp1, hl1, hr1, hd1⟩
  rcases hbc with ⟨hm2, ht2, hp2, hl2, hr2, hd2⟩
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · omega
  · omega
  · omega
  · omega
  · omega
  · omega
  · rcases hStrict with h1 | h2 | h3 | h4 | h5 | h6
    · left; omega
    · right; left; omega
    · right; right; left; omega
    · right; right; right; left; omega
    · right; right; right; right; left; omega
    · right; right; right; right; right; omega

/-- Mixed transitivity: `WeaklyBetter a b` and `Dominates b c` implies `Dominates a c`. -/
theorem dominates_of_weaklyBetter_dominates (a b c : CandidateMetric)
    (hab : WeaklyBetter a b) (hbc : Dominates b c) : Dominates a c := by
  rcases hab with ⟨hm1, ht1, hp1, hl1, hr1, hd1⟩
  rcases hbc with ⟨⟨hm2, ht2, hp2, hl2, hr2, hd2⟩, hStrict⟩
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · omega
  · omega
  · omega
  · omega
  · omega
  · omega
  · rcases hStrict with h1 | h2 | h3 | h4 | h5 | h6
    · left; omega
    · right; left; omega
    · right; right; left; omega
    · right; right; right; left; omega
    · right; right; right; right; left; omega
    · right; right; right; right; right; omega

/-! ### State Machine 1: `ScalarRatchet` (Constrained Scalar Monotone Ratchet) -/

/-- Executable acceptance predicate for `ScalarRatchet`: candidate must satisfy all 5
hard budget bounds AND strictly exceed `incumbent.metric + minEps`. -/
def scalarShouldKeep (b : AutoresearchBudgetSpec) (minEps : Int)
    (incumbent cand : CandidateMetric) : Bool :=
  arFeasibleBool b cand && decide (incumbent.metric + minEps <= cand.metric)

/-- Single step of the constrained scalar autoresearch ratchet. -/
def scalarStep (b : AutoresearchBudgetSpec) (minEps : Int)
    (incumbent cand : CandidateMetric) (valid : Bool) : CandidateMetric × TrialOutcome :=
  if valid then
    if scalarShouldKeep b minEps incumbent cand then
      (cand, .keep)
    else
      (incumbent, .discard)
  else
    (incumbent, .crash)

/-- Multi-step execution of `ScalarRatchet` over an arbitrary sequence of trials. -/
def scalarRun (b : AutoresearchBudgetSpec) (minEps : Int)
    (init : CandidateMetric) : List (CandidateMetric × Bool) → CandidateMetric
  | [] => init
  | (cand, valid) :: rest =>
      scalarRun b minEps (scalarStep b minEps init cand valid).1 rest

/-- `ScalarRatchet` preserves 5-bound feasibility on every step. -/
theorem scalar_accept_preserves_feasibility (b : AutoresearchBudgetSpec) (minEps : Int)
    (incumbent cand : CandidateMetric) (valid : Bool)
    (hInc : ArFeasible b incumbent) :
    ArFeasible b (scalarStep b minEps incumbent cand valid).1 := by
  unfold scalarStep
  cases valid
  · simp [hInc]
  · cases hKeep : scalarShouldKeep b minEps incumbent cand
    · simp [hInc]
    · simp only [↓reduceIte]
      unfold scalarShouldKeep at hKeep
      rw [Bool.and_eq_true] at hKeep
      exact (arFeasibleBool_iff_ArFeasible b cand).mp hKeep.1

/-- `ScalarRatchet` metric is monotonically non-decreasing whenever `0 <= minEps`. -/
theorem scalar_ratchet_monotone (b : AutoresearchBudgetSpec) (minEps : Int)
    (incumbent cand : CandidateMetric) (valid : Bool)
    (hEps : 0 <= minEps) :
    incumbent.metric <= (scalarStep b minEps incumbent cand valid).1.metric := by
  unfold scalarStep
  cases valid
  · simp
  · cases hKeep : scalarShouldKeep b minEps incumbent cand
    · simp
    · simp only [↓reduceIte]
      unfold scalarShouldKeep at hKeep
      rw [Bool.and_eq_true, decide_eq_true_eq] at hKeep
      omega

/-- Every `keep` transition in `ScalarRatchet` strictly improves `metric` when `0 < minEps`. -/
theorem scalar_keep_strictly_improves (b : AutoresearchBudgetSpec) (minEps : Int)
    (incumbent cand : CandidateMetric) (valid : Bool)
    (hEps : 0 < minEps)
    (hOut : (scalarStep b minEps incumbent cand valid).2 = .keep) :
    incumbent.metric < (scalarStep b minEps incumbent cand valid).1.metric := by
  unfold scalarStep at hOut ⊢
  cases valid
  · simp at hOut
  · cases hKeep : scalarShouldKeep b minEps incumbent cand
    · simp [hKeep] at hOut
    · simp only [↓reduceIte]
      unfold scalarShouldKeep at hKeep
      rw [Bool.and_eq_true, decide_eq_true_eq] at hKeep
      omega

/-- Any non-`keep` transition (`discard`, `crash`, etc.) leaves the incumbent untouched. -/
theorem scalar_discard_preserves_incumbent (b : AutoresearchBudgetSpec) (minEps : Int)
    (incumbent cand : CandidateMetric) (valid : Bool)
    (hNotKeep : (scalarStep b minEps incumbent cand valid).2 ≠ .keep) :
    (scalarStep b minEps incumbent cand valid).1 = incumbent := by
  unfold scalarStep at hNotKeep ⊢
  cases valid
  · simp
  · cases hKeep : scalarShouldKeep b minEps incumbent cand
    · simp
    · simp [hKeep] at hNotKeep

/-- End-to-end induction: across any finite sequence of trials, `ScalarRatchet` preserves
5-bound budget feasibility and never regresses below the initial incumbent's metric. -/
theorem scalar_chain_soundness (b : AutoresearchBudgetSpec) (minEps : Int)
    (hEps : 0 <= minEps)
    (trials : List (CandidateMetric × Bool))
    (init : CandidateMetric) (hInit : ArFeasible b init) :
    ArFeasible b (scalarRun b minEps init trials) ∧
    init.metric <= (scalarRun b minEps init trials).metric := by
  induction trials generalizing init with
  | nil =>
      simp only [scalarRun]
      exact ⟨hInit, by omega⟩
  | cons hd tl ih =>
      rcases hd with ⟨cand, valid⟩
      simp only [scalarRun]
      have hStepFeas : ArFeasible b (scalarStep b minEps init cand valid).1 :=
        scalar_accept_preserves_feasibility b minEps init cand valid hInit
      have hStepMono : init.metric <= (scalarStep b minEps init cand valid).1.metric :=
        scalar_ratchet_monotone b minEps init cand valid hEps
      have hTail := ih (scalarStep b minEps init cand valid).1 hStepFeas
      exact ⟨hTail.1, by omega⟩

/-! ### State Machine 2: `ParetoDominanceRatchet` (6-Objective Strict Dominance Ratchet) -/

/-- Executable acceptance predicate for `ParetoDominanceRatchet`: candidate must satisfy
all 5 hard budget bounds AND strictly 6-objective Pareto-dominate the incumbent. -/
def paretoShouldKeep (b : AutoresearchBudgetSpec)
    (incumbent cand : CandidateMetric) : Bool :=
  arFeasibleBool b cand && dominatesBool cand incumbent

/-- Single step of the 6-objective Pareto-dominance autoresearch ratchet. -/
def paretoStep (b : AutoresearchBudgetSpec)
    (incumbent cand : CandidateMetric) (valid : Bool) : CandidateMetric × TrialOutcome :=
  if valid then
    if paretoShouldKeep b incumbent cand then
      (cand, .keep)
    else
      (incumbent, .discard)
  else
    (incumbent, .crash)

/-- Multi-step execution of `ParetoDominanceRatchet`, also recording whether at least one
`keep` transition occurred. -/
def paretoRunTracked (b : AutoresearchBudgetSpec)
    (init : CandidateMetric) (keptAny : Bool) :
    List (CandidateMetric × Bool) → CandidateMetric × Bool
  | [] => (init, keptAny)
  | (cand, valid) :: rest =>
      let res := paretoStep b init cand valid
      paretoRunTracked b res.1 (keptAny || decide (res.2 = .keep)) rest

/-- `ParetoDominanceRatchet` preserves 5-bound feasibility on every step. -/
theorem pareto_accept_preserves_feasibility (b : AutoresearchBudgetSpec)
    (incumbent cand : CandidateMetric) (valid : Bool)
    (hInc : ArFeasible b incumbent) :
    ArFeasible b (paretoStep b incumbent cand valid).1 := by
  unfold paretoStep
  cases valid
  · simp [hInc]
  · cases hKeep : paretoShouldKeep b incumbent cand
    · simp [hInc]
    · simp only [↓reduceIte]
      unfold paretoShouldKeep at hKeep
      rw [Bool.and_eq_true] at hKeep
      exact (arFeasibleBool_iff_ArFeasible b cand).mp hKeep.1

/-- Every step of `ParetoDominanceRatchet` is component-wise `WeaklyBetter` than the
prior incumbent (`metric` non-decreasing AND all 5 cost/risk objectives non-increasing). -/
theorem pareto_ratchet_weakly_better (b : AutoresearchBudgetSpec)
    (incumbent cand : CandidateMetric) (valid : Bool) :
    WeaklyBetter (paretoStep b incumbent cand valid).1 incumbent := by
  unfold paretoStep
  cases valid
  · simp [weaklyBetter_refl]
  · cases hKeep : paretoShouldKeep b incumbent cand
    · simp [weaklyBetter_refl]
    · simp only [↓reduceIte]
      unfold paretoShouldKeep at hKeep
      rw [Bool.and_eq_true] at hKeep
      have hDom : Dominates cand incumbent := (dominatesBool_iff_Dominates cand incumbent).mp hKeep.2
      exact hDom.1

/-- In particular, `ParetoDominanceRatchet` never decreases the primary `metric`. -/
theorem pareto_ratchet_metric_nondecreasing (b : AutoresearchBudgetSpec)
    (incumbent cand : CandidateMetric) (valid : Bool) :
    incumbent.metric <= (paretoStep b incumbent cand valid).1.metric :=
  (pareto_ratchet_weakly_better b incumbent cand valid).1

/-- Every `keep` transition in `ParetoDominanceRatchet` strictly 6-objective Pareto-dominates
the replaced incumbent. -/
theorem pareto_keep_strictly_dominates (b : AutoresearchBudgetSpec)
    (incumbent cand : CandidateMetric) (valid : Bool)
    (hOut : (paretoStep b incumbent cand valid).2 = .keep) :
    Dominates (paretoStep b incumbent cand valid).1 incumbent := by
  unfold paretoStep at hOut ⊢
  cases valid
  · simp at hOut
  · cases hKeep : paretoShouldKeep b incumbent cand
    · simp [hKeep] at hOut
    · simp only [↓reduceIte]
      unfold paretoShouldKeep at hKeep
      rw [Bool.and_eq_true] at hKeep
      exact (dominatesBool_iff_Dominates cand incumbent).mp hKeep.2

/-- Acyclicity: once `next` strictly dominates `prev`, the ratchet can never accept `prev`
to replace `next`. -/
theorem pareto_ratchet_acyclic (b : AutoresearchBudgetSpec)
    (next prev : CandidateMetric) (hDom : Dominates next prev) :
    paretoShouldKeep b next prev = false := by
  cases h : paretoShouldKeep b next prev
  · rfl
  · unfold paretoShouldKeep at h
    rw [Bool.and_eq_true] at h
    have hRev : Dominates prev next := (dominatesBool_iff_Dominates prev next).mp h.2
    exact False.elim (dominates_asymm next prev hDom hRev)

/-- Helper induction for `paretoRunTracked`: tracks both weak improvement and strict
dominance whenever `keptAny` transitions from `false` to `true`. -/
theorem pareto_run_tracked_sound (b : AutoresearchBudgetSpec)
    (trials : List (CandidateMetric × Bool))
    (init : CandidateMetric) (keptAny : Bool)
    (hInit : ArFeasible b init) :
    let out := paretoRunTracked b init keptAny trials
    ArFeasible b out.1 ∧
    WeaklyBetter out.1 init ∧
    (keptAny = false → out.2 = true → Dominates out.1 init) := by
  induction trials generalizing init keptAny with
  | nil =>
      refine ⟨hInit, weaklyBetter_refl init, ?_⟩
      intro hF hT
      simp [paretoRunTracked] at hT
      rw [hF] at hT
      cases hT
  | cons hd tl ih =>
      rcases hd with ⟨cand, valid⟩
      simp only [paretoRunTracked]
      have hStepFeas : ArFeasible b (paretoStep b init cand valid).1 :=
        pareto_accept_preserves_feasibility b init cand valid hInit
      have hStepWeak : WeaklyBetter (paretoStep b init cand valid).1 init :=
        pareto_ratchet_weakly_better b init cand valid
      have hTail := ih (paretoStep b init cand valid).1 (keptAny || decide ((paretoStep b init cand valid).2 = .keep)) hStepFeas
      refine ⟨hTail.1, weaklyBetter_trans _ (paretoStep b init cand valid).1 init hTail.2.1 hStepWeak, ?_⟩
      intro hKeptF hFinalT
      cases hStepEq : decide ((paretoStep b init cand valid).2 = .keep)
      · have hFalseIn : (keptAny || decide ((paretoStep b init cand valid).2 = .keep)) = false := by
          simp [hKeptF, hStepEq]
        have hFinalT' : (paretoRunTracked b (paretoStep b init cand valid).1 (keptAny || decide ((paretoStep b init cand valid).2 = .keep)) tl).2 = true := by
          simpa [hStepEq] using hFinalT
        have hTailDom : Dominates (paretoRunTracked b (paretoStep b init cand valid).1 (keptAny || decide ((paretoStep b init cand valid).2 = .keep)) tl).1 (paretoStep b init cand valid).1 :=
          hTail.2.2 hFalseIn hFinalT'
        simpa [hStepEq] using dominates_of_dominates_weaklyBetter _ (paretoStep b init cand valid).1 init hTailDom hStepWeak
      · have hKeepOut : (paretoStep b init cand valid).2 = .keep := of_decide_eq_true hStepEq
        have hStepDom : Dominates (paretoStep b init cand valid).1 init :=
          pareto_keep_strictly_dominates b init cand valid hKeepOut
        simpa [hStepEq] using dominates_of_weaklyBetter_dominates _ (paretoStep b init cand valid).1 init hTail.2.1 hStepDom

/-- End-to-end chain theorem for `ParetoDominanceRatchet`: across any sequence of trials,
the final incumbent is 5-bound feasible, weakly better on all 6 objectives than `init`, and
strictly dominates `init` if at least one trial was kept. -/
theorem pareto_chain_dominates_initial (b : AutoresearchBudgetSpec)
    (trials : List (CandidateMetric × Bool))
    (init : CandidateMetric) (hInit : ArFeasible b init) :
    let out := paretoRunTracked b init false trials
    ArFeasible b out.1 ∧
    WeaklyBetter out.1 init ∧
    (out.2 = true → Dominates out.1 init) := by
  have h := pareto_run_tracked_sound b trials init false hInit
  exact ⟨h.1, h.2.1, h.2.2 rfl⟩

/-! ### State Machine 3: `FrontierRatchet` (Feasible Pareto Frontier Maintenance) -/

/-- Filter a candidate pool to the 5-bound autoresearch-feasible subset. -/
def filterArFeasible (b : AutoresearchBudgetSpec)
    (cs : List CandidateMetric) : List CandidateMetric :=
  cs.filter (arFeasibleBool b)

/-- Every candidate surviving `filterArFeasible` satisfies 5-bound `ArFeasible`. -/
theorem ar_feasible_filter_sound (b : AutoresearchBudgetSpec)
    (cs : List CandidateMetric) (c : CandidateMetric)
    (hc : c ∈ filterArFeasible b cs) : ArFeasible b c := by
  rw [filterArFeasible, List.mem_filter] at hc
  exact (arFeasibleBool_iff_ArFeasible b c).mp hc.2

/-- Update the feasible non-dominated Pareto frontier with a newly evaluated trial. -/
def frontierUpdate (b : AutoresearchBudgetSpec)
    (pool : List CandidateMetric) (cand : CandidateMetric) (valid : Bool) :
    List CandidateMetric :=
  paretoFrontier (filterArFeasible b (if valid then cand :: pool else pool))

/-- Any champion selected from `frontierUpdate` (e.g. via ACDSO knee-point selection)
simultaneously satisfies all 5 hard resource/risk/robustness constraints AND is strictly
non-dominated across all feasible candidates in the updated pool. -/
theorem frontier_champion_sound (b : AutoresearchBudgetSpec)
    (pool : List CandidateMetric) (cand : CandidateMetric) (valid : Bool)
    (c : CandidateMetric) (hc : c ∈ frontierUpdate b pool cand valid) :
    ArFeasible b c ∧
    (∀ other ∈ filterArFeasible b (if valid then cand :: pool else pool), ¬ Dominates other c) := by
  unfold frontierUpdate at hc
  have hInFeas : c ∈ filterArFeasible b (if valid then cand :: pool else pool) := by
    rw [paretoFrontier, List.mem_filter] at hc
    exact hc.1
  exact ⟨ar_feasible_filter_sound b _ c hInFeas, pareto_frontier_nondominated _ c hc⟩

/-- Infeasible candidates can never enter `frontierUpdate`. -/
theorem frontier_infeasible_excluded (b : AutoresearchBudgetSpec)
    (pool : List CandidateMetric) (cand : CandidateMetric) (valid : Bool)
    (c : CandidateMetric) (hBad : ¬ ArFeasible b c) :
    c ∉ frontierUpdate b pool cand valid := by
  intro hc
  exact hBad (frontier_champion_sound b pool cand valid c hc).1

end AcdsoFormal.Autoresearch
