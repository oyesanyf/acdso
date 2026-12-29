namespace AcdsoFormal.Pareto

/-- Exact fixed-point representation of ACDSO's 6-objective candidate evaluation vector:
maximize `metric`, minimize `(trainTime, peakMem, latency, riskPenalty, robustnessDrop)`. -/
structure CandidateMetric where
  metric : Int
  trainTime : Int
  peakMem : Int
  latency : Int
  riskPenalty : Int
  robustnessDrop : Int
  deriving DecidableEq, Repr

/-- Hard production resource constraints mirroring ACDSO's constraint gatekeeper
(`max_train_time_s`, `max_peak_mem_mb`, `max_latency_ms_per_row`). -/
structure BudgetSpec where
  maxTrainTime : Int
  maxPeakMem : Int
  maxLatency : Int
  deriving DecidableEq, Repr

/-- Propositional feasibility predicate for a candidate under `BudgetSpec`. -/
def Feasible (b : BudgetSpec) (c : CandidateMetric) : Prop :=
  0 <= c.trainTime ∧ c.trainTime <= b.maxTrainTime ∧
  0 <= c.peakMem ∧ c.peakMem <= b.maxPeakMem ∧
  0 <= c.latency ∧ c.latency <= b.maxLatency

/-- Executable boolean feasibility check matching `Feasible`. -/
def feasibleBool (b : BudgetSpec) (c : CandidateMetric) : Bool :=
  decide (0 <= c.trainTime) && decide (c.trainTime <= b.maxTrainTime) &&
  decide (0 <= c.peakMem) && decide (c.peakMem <= b.maxPeakMem) &&
  decide (0 <= c.latency) && decide (c.latency <= b.maxLatency)

/-- Soundness and completeness of `feasibleBool` with respect to `Feasible`. -/
theorem feasibleBool_iff_Feasible (b : BudgetSpec) (c : CandidateMetric) :
    feasibleBool b c = true ↔ Feasible b c := by
  simp [feasibleBool, Feasible, Bool.and_eq_true, decide_eq_true_eq, and_assoc]

/-- Component-wise weak dominance across all 6 ACDSO objectives. -/
def WeaklyBetter (a b : CandidateMetric) : Prop :=
  b.metric <= a.metric ∧
  a.trainTime <= b.trainTime ∧
  a.peakMem <= b.peakMem ∧
  a.latency <= b.latency ∧
  a.riskPenalty <= b.riskPenalty ∧
  a.robustnessDrop <= b.robustnessDrop

/-- Strict improvement on at least one of ACDSO's 6 objectives. -/
def StrictlyBetterOne (a b : CandidateMetric) : Prop :=
  b.metric < a.metric ∨
  a.trainTime < b.trainTime ∨
  a.peakMem < b.peakMem ∨
  a.latency < b.latency ∨
  a.riskPenalty < b.riskPenalty ∨
  a.robustnessDrop < b.robustnessDrop

/-- Strict 6-objective Pareto dominance: `a` dominates `b` iff `a` is weakly better
on all 6 objectives and strictly better on at least one. -/
def Dominates (a b : CandidateMetric) : Prop :=
  WeaklyBetter a b ∧ StrictlyBetterOne a b

/-- Executable boolean Pareto dominance test. -/
def dominatesBool (a b : CandidateMetric) : Bool :=
  (decide (b.metric <= a.metric) &&
   decide (a.trainTime <= b.trainTime) &&
   decide (a.peakMem <= b.peakMem) &&
   decide (a.latency <= b.latency) &&
   decide (a.riskPenalty <= b.riskPenalty) &&
   decide (a.robustnessDrop <= b.robustnessDrop)) &&
  (decide (b.metric < a.metric) ||
   decide (a.trainTime < b.trainTime) ||
   decide (a.peakMem < b.peakMem) ||
   decide (a.latency < b.latency) ||
   decide (a.riskPenalty < b.riskPenalty) ||
   decide (a.robustnessDrop < b.robustnessDrop))

/-- Soundness and completeness of `dominatesBool` with respect to `Dominates`. -/
theorem dominatesBool_iff_Dominates (a b : CandidateMetric) :
    dominatesBool a b = true ↔ Dominates a b := by
  simp [dominatesBool, Dominates, WeaklyBetter, StrictlyBetterOne,
    Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, and_assoc, or_assoc]

/-- Irreflexivity: no candidate can strictly Pareto-dominate itself. -/
theorem dominates_irrefl (a : CandidateMetric) : ¬ Dominates a a := by
  intro h
  rcases h with ⟨_, hStrict⟩
  rcases hStrict with h1 | h2 | h3 | h4 | h5 | h6 <;> omega

/-- Asymmetry: if `a` dominates `b`, then `b` cannot dominate `a`. -/
theorem dominates_asymm (a b : CandidateMetric) (hab : Dominates a b) : ¬ Dominates b a := by
  intro hba
  rcases hab with ⟨⟨hm1, ht1, hp1, hl1, hr1, hd1⟩, hStrict⟩
  rcases hba with ⟨⟨hm2, ht2, hp2, hl2, hr2, hd2⟩, _⟩
  rcases hStrict with h1 | h2 | h3 | h4 | h5 | h6 <;> omega

/-- Transitivity: 6-objective Pareto dominance is a strict partial order. -/
theorem dominates_trans (a b c : CandidateMetric)
    (hab : Dominates a b) (hbc : Dominates b c) : Dominates a c := by
  rcases hab with ⟨⟨hm1, ht1, hp1, hl1, hr1, hd1⟩, hStrict⟩
  rcases hbc with ⟨⟨hm2, ht2, hp2, hl2, hr2, hd2⟩, _⟩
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

/-- Filter a candidate list to the budget-feasible subset. -/
def filterFeasible (b : BudgetSpec) (cs : List CandidateMetric) : List CandidateMetric :=
  cs.filter (feasibleBool b)

/-- Every candidate surviving `filterFeasible` satisfies `Feasible`. -/
theorem feasible_filter_sound (b : BudgetSpec) (cs : List CandidateMetric)
    (c : CandidateMetric) (hc : c ∈ filterFeasible b cs) : Feasible b c := by
  rw [filterFeasible, List.mem_filter] at hc
  exact (feasibleBool_iff_Feasible b c).mp hc.2

/-- Returns `true` iff no candidate in `pool` strictly Pareto-dominates `c`. -/
def isNonDominatedIn (pool : List CandidateMetric) (c : CandidateMetric) : Bool :=
  !(pool.any (fun other => dominatesBool other c))

/-- Compute the non-dominated Pareto frontier of `pool`. -/
def paretoFrontier (pool : List CandidateMetric) : List CandidateMetric :=
  pool.filter (isNonDominatedIn pool)

/-- Every candidate in `paretoFrontier pool` is strictly non-dominated by every element of `pool`. -/
theorem pareto_frontier_nondominated (pool : List CandidateMetric)
    (c : CandidateMetric) (hc : c ∈ paretoFrontier pool) :
    ∀ other ∈ pool, ¬ Dominates other c := by
  rw [paretoFrontier, List.mem_filter] at hc
  intro other hMem hDom
  have hDomBool : dominatesBool other c = true :=
    (dominatesBool_iff_Dominates other c).mpr hDom
  have hAnyTrue : pool.any (fun o => dominatesBool o c) = true :=
    List.any_eq_true.mpr ⟨other, hMem, hDomBool⟩
  have hNotAny : isNonDominatedIn pool c = true := hc.2
  simp [isNonDominatedIn, hAnyTrue] at hNotAny

/-- End-to-end promotion ledger soundness: any champion chosen from
`paretoFrontier (filterFeasible b cs)` simultaneously satisfies every hard resource
budget constraint AND is strictly non-dominated across all budget-feasible candidates. -/
theorem promoted_champion_sound (b : BudgetSpec) (cs : List CandidateMetric)
    (c : CandidateMetric) (hc : c ∈ paretoFrontier (filterFeasible b cs)) :
    Feasible b c ∧ (∀ other ∈ filterFeasible b cs, ¬ Dominates other c) := by
  have hInFeas : c ∈ filterFeasible b cs := by
    rw [paretoFrontier, List.mem_filter] at hc
    exact hc.1
  refine ⟨feasible_filter_sound b cs c hInFeas, ?_⟩
  exact pareto_frontier_nondominated (filterFeasible b cs) c hc

end AcdsoFormal.Pareto
