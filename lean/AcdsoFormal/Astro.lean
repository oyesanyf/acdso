namespace AcdsoFormal.Astro

/-- Scaled integer astrophysical thresholds mirroring ACDSO's fail-closed Gate 0-2 exoplanet
vetting specification (`src/acdso/swarm/agents.py` & `src/acdso/astro/deep_vetting.py`).
All quantities use exact scaled integers so floating-point NaN/rounding bypasses cannot occur. -/
structure AstroThresholds where
  minPeriodMday : Int := 200          -- > 0.200 days
  minDurationMday : Int := 10         -- >= 0.010 days
  maxDurationPeriodDiv : Int := 4     -- duration <= period / 4 (0.25 * P)
  minDepthPpm : Int := 50             -- >= 50 ppm
  maxDepthPpm : Int := 50000          -- <= 50,000 ppm (5% planetary ceiling)
  minSnrMilli : Int := 7100           -- >= 7.100 white SNR
  minSdeMilli : Int := 6500           -- >= 6.500 BLS SDE
  minTransits : Int := 3              -- >= 3 transits
  maxOddEvenMsigma : Int := 3000      -- < 3.000 sigma
  maxSecondarySnrMilli : Int := 3500  -- < 3.500 SNR when depth ratio >= 0.15
  minSecDepthRatioMilli : Int := 150  -- >= 15% of primary depth
  maxVShapeMilli : Int := 850         -- <= 0.850 trapezoid V-shape metric
  maxRpMjup : Int := 2200             -- <= 2.200 R_jup companion radius
  /-- Exact squared planetary ceiling for `undilutedDepthPpm * rStarMrsun^2`:
      `(2.2 * R_J / R_sun)^2 * 10^12 = (2.2 / 9.7311587)^2 * 10^12 ≈ 51_111_200_000`. -/
  maxUndilutedRpSqScaled : Int := 51111200000
  deepRadiusRequiredPpm : Int := 30000 -- > 30,000 ppm requires measured stellar radius
  maxRuweMilli : Int := 2500          -- <= 2.500 Gaia DR3 RUWE
  maxDurationRatioMilli : Int := 2500 -- <= 2.500 x circular equatorial T14_max
  maxCentroidMsigma : Int := 3000     -- < 3.000 sigma LC centroid shift
  maxTpfMsigma : Int := 3000          -- < 3.000 sigma TPF difference-image centroid shift
  deriving DecidableEq, Repr

/-- Canonical default ACDSO exoplanet vetting thresholds. -/
def defaultThresholds : AstroThresholds := {}

/-- Exact fixed-point representation of an exoplanet candidate vetting packet.
Every nullable measurement is `Option Int` (or `Option Bool`); `NaN` / `Inf` / missing
measurements map to `none` before entering the kernel and fail closed wherever required. -/
structure AstroCandidateSpec where
  periodMday : Option Int
  durationMday : Option Int
  depthPpm : Option Int
  dilutionMilli : Int := 1000         -- (1 + contamination_ratio) * 1000, clamped >= 1000
  snrMilli : Option Int
  sdeMilli : Option Int
  nTransits : Int
  oddEvenMsigma : Option Int
  secondarySnrMilli : Option Int
  secondaryDepthPpm : Option Int
  eccentricSecondaryFlag : Bool
  grazingVShapeFlag : Bool
  vShapeMilli : Option Int
  giantEbFlag : Bool
  impliedRpMjup : Option Int
  stellarRadiusMrsun : Option Int
  gaiaRuweMilli : Option Int
  durationRatioMilli : Option Int := none
  sinusoidalFlag : Bool
  singleSectorNonPersistent : Bool
  singleTransitDominanceFlag : Bool
  momentumDumpArtifactFlag : Bool
  nonPersistentOosFlag : Bool
  knownCatalogEbOrFp : Bool
  centroidMsigma : Option Int
  tpfOffTargetFlag : Bool
  tpfCentroidMsigma : Option Int
  deepVettingEnabled : Bool
  gate2InjectionPassed : Option Bool
  deriving DecidableEq, Repr

/-- Clamp dilution factor `(1 + C) * 1000` to at least `1000` (`C >= 0`). -/
def clampedDilutionMilli (dilMilli : Int) : Int :=
  if dilMilli < 1000 then 1000 else dilMilli

/-- Exact integer lower bound on undiluted transit depth in ppm:
`floor(depthPpm * max(1000, dilutionMilli) / 1000)`. -/
def undilutedDepthPpm (depthPpm dilMilli : Int) : Int :=
  (depthPpm * clampedDilutionMilli dilMilli) / 1000

/-- Dilution monotonicity law: for any non-negative observed depth and any crowding
contamination ratio `C >= 0` (`dilMilli >= 1000`), undiluted transit depth is never
smaller than observed depth. Adding background starlight can only make a companion
larger, never smaller. -/
theorem undiluted_depth_ge_observed (d dil : Int) (hd : 0 <= d) :
    d <= undilutedDepthPpm d dil := by
  unfold undilutedDepthPpm clampedDilutionMilli
  have hDil : (1000 : Int) <= (if dil < 1000 then 1000 else dil) := by
    split <;> omega
  have hMul : d * 1000 <= d * (if dil < 1000 then 1000 else dil) :=
    Int.mul_le_mul_of_nonneg_left hDil hd
  omega

/-- Exact squared-radius companion bound (`undiluted_depth * R_*^2 > maxUndilutedRpSqScaled`)
avoiding floating-point `sqrt` loss. -/
def companionRadiusSqExceedsLimit (th : AstroThresholds) (depthPpm dilMilli rStarMrsun : Int) : Bool :=
  decide (0 < depthPpm) && decide (0 < rStarMrsun) &&
    decide (th.maxUndilutedRpSqScaled < undilutedDepthPpm depthPpm dilMilli * (rStarMrsun * rStarMrsun))

/-- Monotonicity of the squared companion-radius bound in stellar radius:
for fixed positive depth, a larger star can only increase `undiluted_depth * R_*^2`. -/
theorem companion_radius_sq_monotone_in_rstar (d dil r1 r2 : Int)
    (hd : 0 <= d) (hr1 : 0 <= r1) (hle : r1 <= r2) :
    undilutedDepthPpm d dil * (r1 * r1) <= undilutedDepthPpm d dil * (r2 * r2) := by
  have hu : 0 <= undilutedDepthPpm d dil := by
    have hge := undiluted_depth_ge_observed d dil hd
    omega
  have hr2 : 0 <= r2 := by omega
  have hsq : r1 * r1 <= r2 * r2 := by
    have h1 : r1 * r1 <= r1 * r2 := Int.mul_le_mul_of_nonneg_left hle hr1
    have h2 : r1 * r2 <= r2 * r2 := Int.mul_le_mul_of_nonneg_right hle hr2
    omega
  exact Int.mul_le_mul_of_nonneg_left hsq hu

/-- Nearby eclipsing binary (NEB) flux-feasibility predicate:
a neighbor contributing `neighborFluxRatioPpm` (ppm of total aperture flux) can induce
at most `neighborFluxRatioPpm` even at a 100% total eclipse. -/
def nebCanExplainDepth (neighborFluxRatioPpm observedDepthPpm : Int) : Bool :=
  decide (observedDepthPpm <= neighborFluxRatioPpm)

/-- Formal NEB exclusion theorem: any neighbor whose aperture flux ratio is strictly smaller
than the observed transit depth cannot alone explain the observed transit dip. -/
theorem neb_flux_ratio_lower_bound (fNb dObs : Int) (hSmall : fNb < dObs) :
    nebCanExplainDepth fNb dObs = false := by
  unfold nebCanExplainDepth
  simp only [decide_eq_false_iff_not]
  omega

/-- Exact integer Kepler circular-orbit consistency helper:
checks `(4 * pi^2 / (G * M_sun))`-scaled period-duration ratio invariant (`T14 <= 0.25 * P`)
and optional Gaia-calibrated `durationRatioMilli <= maxDurationRatioMilli`. -/
def durationPhysicalProp (th : AstroThresholds) (c : AstroCandidateSpec) : Prop :=
  (match c.durationMday, c.periodMday with
   | some d, some p => th.minDurationMday <= d ∧ th.maxDurationPeriodDiv * d <= p
   | _, _ => False) ∧
  (match c.durationRatioMilli with
   | some dr => dr <= th.maxDurationRatioMilli
   | none => True)

def durationPhysicalBool (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  (match c.durationMday, c.periodMday with
   | some d, some p => decide (th.minDurationMday <= d) && decide (th.maxDurationPeriodDiv * d <= p)
   | _, _ => false) &&
  (match c.durationRatioMilli with
   | some dr => decide (dr <= th.maxDurationRatioMilli)
   | none => true)

theorem durationPhysicalBool_iff (th : AstroThresholds) (c : AstroCandidateSpec) :
    durationPhysicalBool th c = true ↔ durationPhysicalProp th c := by
  unfold durationPhysicalBool durationPhysicalProp
  cases c.durationMday <;> cases c.periodMday <;> cases c.durationRatioMilli <;>
    simp [Bool.and_eq_true, decide_eq_true_eq, and_assoc]

/-! ### Gate 0: Signal Significance, Minimum Transits & Planetary Depth/Duration Bounds -/

def Gate0Pass (th : AstroThresholds) (c : AstroCandidateSpec) : Prop :=
  (match c.periodMday with | some p => th.minPeriodMday < p | none => False) ∧
  (match c.durationMday, c.periodMday with
   | some d, some p => th.minDurationMday <= d ∧ th.maxDurationPeriodDiv * d <= p
   | _, _ => False) ∧
  (match c.depthPpm with | some d => th.minDepthPpm <= d ∧ d <= th.maxDepthPpm | none => False) ∧
  (match c.snrMilli with | some s => th.minSnrMilli <= s | none => False) ∧
  (match c.sdeMilli with | some s => th.minSdeMilli <= s | none => False) ∧
  (th.minTransits <= c.nTransits)

def gate0Bool (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  (match c.periodMday with | some p => decide (th.minPeriodMday < p) | none => false) &&
  (match c.durationMday, c.periodMday with
   | some d, some p => decide (th.minDurationMday <= d) && decide (th.maxDurationPeriodDiv * d <= p)
   | _, _ => false) &&
  (match c.depthPpm with | some d => decide (th.minDepthPpm <= d) && decide (d <= th.maxDepthPpm) | none => false) &&
  (match c.snrMilli with | some s => decide (th.minSnrMilli <= s) | none => false) &&
  (match c.sdeMilli with | some s => decide (th.minSdeMilli <= s) | none => false) &&
  decide (th.minTransits <= c.nTransits)

theorem gate0Bool_iff_Gate0Pass (th : AstroThresholds) (c : AstroCandidateSpec) :
    gate0Bool th c = true ↔ Gate0Pass th c := by
  unfold gate0Bool Gate0Pass
  cases c.periodMday <;> cases c.durationMday <;> cases c.depthPpm <;>
    cases c.snrMilli <;> cases c.sdeMilli <;>
    simp [Bool.and_eq_true, decide_eq_true_eq, and_assoc]

/-! ### Gate 1: Adversarial Eclipsing-Binary, Dilution-Radius & Stellar Variability Rejection -/

def secDepthRatioSignificant (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  match c.secondaryDepthPpm, c.depthPpm with
  | some sd, some d =>
      if 0 < d then decide (th.minSecDepthRatioMilli * d <= sd * 1000) else true
  | _, _ => true

def secondaryCleanBool (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  match c.secondarySnrMilli with
  | none => false
  | some s => !(decide (th.maxSecondarySnrMilli <= s) && secDepthRatioSignificant th c)

def companionRadiusCleanBool (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  (!c.giantEbFlag) &&
  (match c.impliedRpMjup with | some r => decide (r <= th.maxRpMjup) | none => true) &&
  (match c.depthPpm, c.stellarRadiusMrsun with
   | some d, some rs => !companionRadiusSqExceedsLimit th d c.dilutionMilli rs
   | _, _ => true)

def deepTransitRadiusVerifiedBool (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  match c.depthPpm with
  | some d =>
      if th.deepRadiusRequiredPpm < d then
        match c.stellarRadiusMrsun with
        | some rs => decide (0 < rs)
        | none => false
      else true
  | none => true

def gate1Bool (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  (match c.oddEvenMsigma with | some oe => decide (0 <= oe) && decide (oe < th.maxOddEvenMsigma) | none => false) &&
  secondaryCleanBool th c &&
  (!c.eccentricSecondaryFlag) &&
  (!c.grazingVShapeFlag) &&
  (match c.vShapeMilli with | some v => decide (v <= th.maxVShapeMilli) | none => true) &&
  companionRadiusCleanBool th c &&
  deepTransitRadiusVerifiedBool th c &&
  (match c.gaiaRuweMilli with | some r => decide (r <= th.maxRuweMilli) | none => true) &&
  (match c.durationRatioMilli with | some dr => decide (dr <= th.maxDurationRatioMilli) | none => true) &&
  (!c.sinusoidalFlag) &&
  (!c.singleSectorNonPersistent) &&
  (!c.singleTransitDominanceFlag) &&
  (!c.momentumDumpArtifactFlag) &&
  (!c.nonPersistentOosFlag) &&
  (!c.knownCatalogEbOrFp)

def Gate1Pass (th : AstroThresholds) (c : AstroCandidateSpec) : Prop :=
  (match c.oddEvenMsigma with | some oe => 0 <= oe ∧ oe < th.maxOddEvenMsigma | none => False) ∧
  (secondaryCleanBool th c = true) ∧
  (c.eccentricSecondaryFlag = false) ∧
  (c.grazingVShapeFlag = false) ∧
  (match c.vShapeMilli with | some v => v <= th.maxVShapeMilli | none => True) ∧
  (companionRadiusCleanBool th c = true) ∧
  (deepTransitRadiusVerifiedBool th c = true) ∧
  (match c.gaiaRuweMilli with | some r => r <= th.maxRuweMilli | none => True) ∧
  (match c.durationRatioMilli with | some dr => dr <= th.maxDurationRatioMilli | none => True) ∧
  (c.sinusoidalFlag = false) ∧
  (c.singleSectorNonPersistent = false) ∧
  (c.singleTransitDominanceFlag = false) ∧
  (c.momentumDumpArtifactFlag = false) ∧
  (c.nonPersistentOosFlag = false) ∧
  (c.knownCatalogEbOrFp = false)

theorem gate1Bool_iff_Gate1Pass (th : AstroThresholds) (c : AstroCandidateSpec) :
    gate1Bool th c = true ↔ Gate1Pass th c := by
  unfold gate1Bool Gate1Pass
  cases c.oddEvenMsigma <;> cases c.vShapeMilli <;> cases c.gaiaRuweMilli <;>
    cases c.durationRatioMilli <;>
    simp [Bool.and_eq_true, decide_eq_true_eq, and_assoc]

/-! ### Gate 2: Fail-Closed Centroid (LC + TPF Difference Image) & Injection-Recovery Closure -/

def tpfCentroidCleanBool (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  if c.tpfOffTargetFlag then false
  else
    match c.tpfCentroidMsigma with
    | some s => decide (0 <= s) && decide (s < th.maxTpfMsigma)
    | none => !c.deepVettingEnabled

def gate2InjCleanBool (c : AstroCandidateSpec) : Bool :=
  match c.gate2InjectionPassed with
  | some true => true
  | some false => false
  | none => !c.deepVettingEnabled

def gate2Bool (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  (match c.centroidMsigma with | some s => decide (0 <= s) && decide (s < th.maxCentroidMsigma) | none => false) &&
  tpfCentroidCleanBool th c &&
  gate2InjCleanBool c

def Gate2Pass (th : AstroThresholds) (c : AstroCandidateSpec) : Prop :=
  (match c.centroidMsigma with | some s => 0 <= s ∧ s < th.maxCentroidMsigma | none => False) ∧
  (tpfCentroidCleanBool th c = true) ∧
  (gate2InjCleanBool c = true)

theorem gate2Bool_iff_Gate2Pass (th : AstroThresholds) (c : AstroCandidateSpec) :
    gate2Bool th c = true ↔ Gate2Pass th c := by
  unfold gate2Bool Gate2Pass
  cases c.centroidMsigma <;> simp [Bool.and_eq_true, decide_eq_true_eq, and_assoc]

/-! ### Combined Fail-Closed Promotion Gate & Zero-Bypass Safety Theorems -/

def AstroPromotable (th : AstroThresholds) (c : AstroCandidateSpec) : Prop :=
  Gate0Pass th c ∧ Gate1Pass th c ∧ Gate2Pass th c

def astroPromoteBool (th : AstroThresholds) (c : AstroCandidateSpec) : Bool :=
  gate0Bool th c && gate1Bool th c && gate2Bool th c

/-- Headline soundness and completeness theorem: executable `astroPromoteBool` returns `true`
if and only if all three fail-closed astrophysical gates (`Gate0Pass`, `Gate1Pass`, `Gate2Pass`)
hold simultaneously. -/
theorem astroPromoteBool_iff_AstroPromotable (th : AstroThresholds) (c : AstroCandidateSpec) :
    astroPromoteBool th c = true ↔ AstroPromotable th c := by
  unfold astroPromoteBool AstroPromotable
  rw [Bool.and_eq_true, Bool.and_eq_true,
    gate0Bool_iff_Gate0Pass, gate1Bool_iff_Gate1Pass, gate2Bool_iff_Gate2Pass, and_assoc]

/-- Zero-Bypass Theorem 1: Under deep vetting, a missing TPF difference-image centroid
(`tpfCentroidMsigma = none`, e.g., TIC 379163992 prior to PR #28) can NEVER be promoted. -/
theorem missing_tpf_never_promoted (th : AstroThresholds) (c : AstroCandidateSpec)
    (hDeep : c.deepVettingEnabled = true)
    (hNoTpf : c.tpfCentroidMsigma = none) :
    astroPromoteBool th c = false := by
  unfold astroPromoteBool gate2Bool tpfCentroidCleanBool
  rw [hDeep, hNoTpf]
  cases c.tpfOffTargetFlag <;> simp

/-- Zero-Bypass Theorem 2: Under deep vetting, a missing or failed Gate 2 injection-recovery
closure (`gate2InjectionPassed ≠ some true`) can NEVER be promoted. -/
theorem missing_gate2_never_promoted (th : AstroThresholds) (c : AstroCandidateSpec)
    (hDeep : c.deepVettingEnabled = true)
    (hNoG2 : c.gate2InjectionPassed ≠ some true) :
    astroPromoteBool th c = false := by
  unfold astroPromoteBool gate2Bool gate2InjCleanBool
  cases hG2 : c.gate2InjectionPassed with
  | none =>
      rw [hDeep]
      simp
  | some b =>
      cases b with
      | true => exact False.elim (hNoG2 hG2)
      | false => simp

/-- Zero-Bypass Theorem 3: Any TPF difference-image centroid offset at or above `maxTpfMsigma`
(3.0 sigma) can NEVER be promoted. -/
theorem off_target_tpf_never_promoted (th : AstroThresholds) (c : AstroCandidateSpec)
    (s : Int) (hTpf : c.tpfCentroidMsigma = some s) (hOff : th.maxTpfMsigma <= s) :
    astroPromoteBool th c = false := by
  unfold astroPromoteBool gate2Bool tpfCentroidCleanBool
  rw [hTpf]
  have hLt : decide (s < th.maxTpfMsigma) = false := by
    simp only [decide_eq_false_iff_not]
    omega
  cases c.tpfOffTargetFlag <;> simp [hLt]

/-- Zero-Bypass Theorem 4: Any transit deeper than `maxDepthPpm` (50,000 ppm, e.g.,
TIC 321545682 at 104,433 ppm) can NEVER be promoted. -/
theorem depth_over_cap_never_promoted (th : AstroThresholds) (c : AstroCandidateSpec)
    (d : Int) (hDepth : c.depthPpm = some d) (hOver : th.maxDepthPpm < d) :
    astroPromoteBool th c = false := by
  unfold astroPromoteBool gate0Bool
  rw [hDepth]
  have hFalse : decide (d <= th.maxDepthPpm) = false := by
    simp only [decide_eq_false_iff_not]
    omega
  simp [hFalse]

/-- Zero-Bypass Theorem 5: Any candidate whose undiluted quadratic companion radius exceeds
the planetary ceiling (`2.2 R_jup`) can NEVER be promoted. -/
theorem giant_companion_never_promoted (th : AstroThresholds) (c : AstroCandidateSpec)
    (d rs : Int)
    (hDepth : c.depthPpm = some d)
    (hRad : c.stellarRadiusMrsun = some rs)
    (hExceed : companionRadiusSqExceedsLimit th d c.dilutionMilli rs = true) :
    astroPromoteBool th c = false := by
  unfold astroPromoteBool gate1Bool companionRadiusCleanBool
  simp [hDepth, hRad, hExceed]

/-- Zero-Bypass Theorem 6: Any candidate with Gaia DR3 RUWE strictly above `maxRuweMilli` (2.5)
can NEVER be promoted. -/
theorem high_ruwe_never_promoted (th : AstroThresholds) (c : AstroCandidateSpec)
    (r : Int) (hRuwe : c.gaiaRuweMilli = some r) (hHigh : th.maxRuweMilli < r) :
    astroPromoteBool th c = false := by
  unfold astroPromoteBool gate1Bool
  rw [hRuwe]
  have hFalse : decide (r <= th.maxRuweMilli) = false := by
    simp only [decide_eq_false_iff_not]
    omega
  simp [hFalse]

/-- Zero-Bypass Theorem 7: Any candidate matched as a known eclipsing binary or false positive
in external catalogs (Villanova TESS EB, VSX, Gaia DR3 VEB, ExoFOP FP) can NEVER be promoted. -/
theorem catalog_eb_never_promoted (th : AstroThresholds) (c : AstroCandidateSpec)
    (hCat : c.knownCatalogEbOrFp = true) :
    astroPromoteBool th c = false := by
  unfold astroPromoteBool gate1Bool
  rw [hCat]
  simp

/-- Zero-Bypass Theorem 8: Any deep transit (`> 30,000 ppm`) lacking a measured positive stellar
radius (`stellarRadiusMrsun = none`) can NEVER be promoted. -/
theorem deep_unverified_radius_never_promoted (th : AstroThresholds) (c : AstroCandidateSpec)
    (d : Int) (hDepth : c.depthPpm = some d) (hDeep : th.deepRadiusRequiredPpm < d)
    (hNoRad : c.stellarRadiusMrsun = none) :
    astroPromoteBool th c = false := by
  unfold astroPromoteBool gate1Bool deepTransitRadiusVerifiedBool
  rw [hDepth, hNoRad]
  simp [hDeep]

/-- Exhaustive failure-reason extractor aligned with Python's `evaluate_fail_closed_vetting`. -/
def astroFailureReasons (th : AstroThresholds) (c : AstroCandidateSpec) : List String :=
  let pushIf (cond : Bool) (tag : String) (acc : List String) : List String :=
    if cond then acc ++ [tag] else acc
  let r0 : List String := []
  let r0 := pushIf
    (match c.periodMday with | some p => !(decide (th.minPeriodMday < p)) | none => true)
    "gate0:invalid_period" r0
  let r0 := pushIf
    (match c.durationMday, c.periodMday with
     | some d, some p => !(decide (th.minDurationMday <= d) && decide (th.maxDurationPeriodDiv * d <= p))
     | _, _ => true)
    "gate0:unphysical_transit_duration" r0
  let r0 := pushIf
    (match c.depthPpm with
     | some d => !(decide (th.minDepthPpm <= d) && decide (d <= th.maxDepthPpm))
     | none => true)
    "gate0:depth_outside_planetary_bounds" r0
  let r0 := pushIf
    (match c.snrMilli with | some s => !(decide (th.minSnrMilli <= s)) | none => true)
    "gate0:snr_below_threshold_7.1" r0
  let r0 := pushIf
    (match c.sdeMilli with | some s => !(decide (th.minSdeMilli <= s)) | none => true)
    "gate0:sde_below_threshold_6.5" r0
  let r0 := pushIf (!(decide (th.minTransits <= c.nTransits))) "gate0:fewer_than_3_transits" r0
  let r1 := pushIf
    (match c.oddEvenMsigma with
     | some oe => !(decide (0 <= oe) && decide (oe < th.maxOddEvenMsigma))
     | none => true)
    "gate1:odd_even_depth_mismatch" r0
  let r1 := pushIf (!secondaryCleanBool th c) "gate1:secondary_eclipse_detected" r1
  let r1 := pushIf c.eccentricSecondaryFlag "gate1:eccentric_secondary_eclipse_detected" r1
  let r1 := pushIf
    (c.grazingVShapeFlag ||
      (match c.vShapeMilli with | some v => decide (th.maxVShapeMilli < v) | none => false))
    "gate1:v_shaped_grazing_eb" r1
  let r1 := pushIf (!companionRadiusCleanBool th c) "gate1:giant_companion_radius_gt_2.2_rjup" r1
  let r1 := pushIf (!deepTransitRadiusVerifiedBool th c) "gate1:deep_transit_unverified_stellar_radius" r1
  let r1 := pushIf
    (match c.gaiaRuweMilli with | some r => decide (th.maxRuweMilli < r) | none => false)
    "gate1:gaia_ruwe_astrometric_binary" r1
  let r1 := pushIf
    (match c.durationRatioMilli with | some dr => decide (th.maxDurationRatioMilli < dr) | none => false)
    "gate1:unphysical_kepler_duration_ratio" r1
  let r1 := pushIf c.sinusoidalFlag "gate1:sinusoidal_ellipsoidal_modulation" r1
  let r1 := pushIf c.singleSectorNonPersistent "gate1:single_sector_non_persistent" r1
  let r1 := pushIf c.singleTransitDominanceFlag "gate1:single_transit_outlier_dominance" r1
  let r1 := pushIf c.momentumDumpArtifactFlag "gate1:momentum_dump_coincident_artifact" r1
  let r1 := pushIf c.nonPersistentOosFlag "gate1:non_persistent_out_of_sample_sectors" r1
  let r1 := pushIf c.knownCatalogEbOrFp "gate1:known_catalog_eb_or_fp" r1
  let r2 := pushIf
    (match c.centroidMsigma with | none => true | some _ => false)
    "gate2:centroid_vetting_missing" r1
  let r2 := pushIf
    (match c.centroidMsigma with
     | some s => !(decide (0 <= s) && decide (s < th.maxCentroidMsigma))
     | none => false)
    "gate2:centroid_shift_exceeds_3sigma" r2
  let r2 := pushIf
    (c.tpfOffTargetFlag ||
      (match c.tpfCentroidMsigma with
       | some s => !(decide (0 <= s) && decide (s < th.maxTpfMsigma))
       | none => false))
    "gate2:tpf_difference_image_off_target_neb" r2
  let r2 := pushIf
    ((!c.tpfOffTargetFlag) && c.deepVettingEnabled &&
      (match c.tpfCentroidMsigma with | none => true | some _ => false))
    "gate2:tpf_difference_image_missing" r2
  let r2 := pushIf
    (match c.gate2InjectionPassed with | some false => true | _ => false)
    "gate2:injection_recovery_closure_failed" r2
  let r2 := pushIf
    (c.deepVettingEnabled &&
      (match c.gate2InjectionPassed with | none => true | _ => false))
    "gate2:injection_recovery_missing" r2
  r2

/-! ### Multi-Computer Fleet Merge Algebra (Refutation Dominance Lattice) -/

/-- Disposition lattice element for multi-computer SQLite / GitHub shard merging. -/
inductive FleetVerdict where
  | unknown
  | promoted
  | refuted
  deriving DecidableEq, Repr

/-- Join operator for combining candidate verdicts across computers:
`refuted` strictly dominates `promoted`, which strictly dominates `unknown`. -/
def mergeFleetVerdict (a b : FleetVerdict) : FleetVerdict :=
  match a, b with
  | .refuted, _ => .refuted
  | _, .refuted => .refuted
  | .promoted, _ => .promoted
  | _, .promoted => .promoted
  | .unknown, .unknown => .unknown

theorem fleet_merge_comm (a b : FleetVerdict) :
    mergeFleetVerdict a b = mergeFleetVerdict b a := by
  cases a <;> cases b <;> rfl

theorem fleet_merge_assoc (a b c : FleetVerdict) :
    mergeFleetVerdict (mergeFleetVerdict a b) c =
      mergeFleetVerdict a (mergeFleetVerdict b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem fleet_merge_idem (a : FleetVerdict) :
    mergeFleetVerdict a a = a := by
  cases a <;> rfl

theorem refuted_dominates_promoted (v : FleetVerdict) :
    mergeFleetVerdict .refuted v = .refuted ∧ mergeFleetVerdict v .refuted = .refuted := by
  cases v <;> exact ⟨rfl, rfl⟩

end AcdsoFormal.Astro
