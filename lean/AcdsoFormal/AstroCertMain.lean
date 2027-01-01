import AcdsoFormal.Astro

namespace AcdsoFormal.AstroCertMain

open AcdsoFormal.Astro

/-!
Standalone zero-DLL native Lean 4 exoplanet formal certificate verifier compiled by `lake.exe`.

Reads one JSON object per line on `stdin` (supports both single-candidate mode and multi-line
JSONL batch mode) and prints one RFC 8259 JSON certificate per line on `stdout`.
Uses only Lean 4 `Init` (zero `libleanshared.dll` dependency) so the compiled binary runs
standalone in ~10-20ms per candidate on Windows, Linux, and macOS.
-/

private def isWs (c : Char) : Bool :=
  c == ' ' || c == '\t' || c == '\r' || c == '\n'

private def skipWs (cs : List Char) : List Char :=
  match cs with
  | c :: rest => if isWs c then skipWs rest else cs
  | [] => []

private def parseStringAux : List Char → List Char → Option (String × List Char)
  | [], _ => none
  | '"' :: rest, acc => some (String.ofList acc.reverse, rest)
  | '\\' :: esc :: rest, acc =>
      let ch := match esc with
        | '"' => '"'
        | '\\' => '\\'
        | '/' => '/'
        | 'n' => '\n'
        | 'r' => '\r'
        | 't' => '\t'
        | _ => esc
      parseStringAux rest (ch :: acc)
  | c :: rest, acc => parseStringAux rest (c :: acc)

private def parseJsonString (cs : List Char) : Option (String × List Char) :=
  match skipWs cs with
  | '"' :: rest => parseStringAux rest []
  | _ => none

private inductive RawVal where
  | vNull
  | vBool (b : Bool)
  | vInt (n : Int)
  | vStr (s : String)
  deriving Repr

private def isDigit (c : Char) : Bool :=
  '0' <= c && c <= '9'

private def parseDigits (cs : List Char) (acc : Int) : Int × List Char :=
  match cs with
  | c :: rest =>
      if isDigit c then
        let d : Int := Int.ofNat (c.toNat - '0'.toNat)
        parseDigits rest (acc * 10 + d)
      else (acc, cs)
  | [] => (acc, [])

private def parseJsonInt (cs : List Char) : Option (Int × List Char) :=
  match skipWs cs with
  | '-' :: c :: rest =>
      if isDigit c then
        let (mag, rem) := parseDigits (c :: rest) 0
        some (-mag, rem)
      else none
  | c :: rest =>
      if isDigit c then
        let (mag, rem) := parseDigits (c :: rest) 0
        some (mag, rem)
      else none
  | _ => none

private def matchKeyword (kw : List Char) (cs : List Char) : Option (List Char) :=
  match kw, cs with
  | [], rest => some rest
  | k :: ks, c :: rest => if k == c then matchKeyword ks rest else none
  | _, [] => none

private def parseRawVal (cs : List Char) : Option (RawVal × List Char) :=
  let cs := skipWs cs
  match cs with
  | '"' :: _ =>
      match parseJsonString cs with
      | some (s, rest) => some (.vStr s, rest)
      | none => none
  | 't' :: _ =>
      match matchKeyword ['t', 'r', 'u', 'e'] cs with
      | some rest => some (.vBool true, rest)
      | none => none
  | 'f' :: _ =>
      match matchKeyword ['f', 'a', 'l', 's', 'e'] cs with
      | some rest => some (.vBool false, rest)
      | none => none
  | 'n' :: _ =>
      match matchKeyword ['n', 'u', 'l', 'l'] cs with
      | some rest => some (.vNull, rest)
      | none => none
  | _ =>
      match parseJsonInt cs with
      | some (n, rest) => some (.vInt n, rest)
      | none => none

private partial def parsePairs (cs : List Char) (acc : List (String × RawVal)) :
    Option (List (String × RawVal)) :=
  let cs := skipWs cs
  match cs with
  | '}' :: _ => some acc.reverse
  | _ =>
      match parseJsonString cs with
      | none => none
      | some (k, afterKey) =>
          match skipWs afterKey with
          | ':' :: afterColon =>
              match parseRawVal afterColon with
              | none => none
              | some (v, afterVal) =>
                  let afterVal := skipWs afterVal
                  match afterVal with
                  | ',' :: nextCs => parsePairs nextCs ((k, v) :: acc)
                  | '}' :: _ => some (((k, v) :: acc).reverse)
                  | _ => none
          | _ => none

private def parseFlatJsonObject (line : String) : Option (List (String × RawVal)) :=
  match skipWs line.toList with
  | '{' :: rest => parsePairs rest []
  | _ => none

private def lookupVal (pairs : List (String × RawVal)) (key : String) : Option RawVal :=
  match pairs with
  | [] => none
  | (k, v) :: rest => if k == key then some v else lookupVal rest key

private def getOptInt (pairs : List (String × RawVal)) (key : String) : Option Int :=
  match lookupVal pairs key with
  | some (.vInt n) => some n
  | _ => none

private def getIntDefault (pairs : List (String × RawVal)) (key : String) (dflt : Int) : Int :=
  match lookupVal pairs key with
  | some (.vInt n) => n
  | _ => dflt

private def getBoolDefault (pairs : List (String × RawVal)) (key : String) (dflt : Bool) : Bool :=
  match lookupVal pairs key with
  | some (.vBool b) => b
  | _ => dflt

private def getOptBool (pairs : List (String × RawVal)) (key : String) : Option Bool :=
  match lookupVal pairs key with
  | some (.vBool b) => some b
  | _ => none

private def decodeCandidateSpec (pairs : List (String × RawVal)) : AstroCandidateSpec :=
  { periodMday := getOptInt pairs "period_mday"
    durationMday := getOptInt pairs "duration_mday"
    depthPpm := getOptInt pairs "depth_ppm"
    dilutionMilli := getIntDefault pairs "dilution_milli" 1000
    snrMilli := getOptInt pairs "snr_milli"
    sdeMilli := getOptInt pairs "sde_milli"
    nTransits := getIntDefault pairs "n_transits" 0
    oddEvenMsigma := getOptInt pairs "odd_even_msigma"
    secondarySnrMilli := getOptInt pairs "secondary_snr_milli"
    secondaryDepthPpm := getOptInt pairs "secondary_depth_ppm"
    eccentricSecondaryFlag := getBoolDefault pairs "eccentric_secondary_flag" false
    grazingVShapeFlag := getBoolDefault pairs "grazing_v_shape_flag" false
    vShapeMilli := getOptInt pairs "v_shape_milli"
    giantEbFlag := getBoolDefault pairs "giant_eb_flag" false
    impliedRpMjup := getOptInt pairs "implied_rp_mjup"
    stellarRadiusMrsun := getOptInt pairs "stellar_radius_mrsun"
    gaiaRuweMilli := getOptInt pairs "gaia_ruwe_milli"
    durationRatioMilli := getOptInt pairs "duration_ratio_milli"
    sinusoidalFlag := getBoolDefault pairs "sinusoidal_flag" false
    singleSectorNonPersistent := getBoolDefault pairs "single_sector_non_persistent" false
    singleTransitDominanceFlag := getBoolDefault pairs "single_transit_dominance_flag" false
    momentumDumpArtifactFlag := getBoolDefault pairs "momentum_dump_artifact_flag" false
    nonPersistentOosFlag := getBoolDefault pairs "non_persistent_oos_flag" false
    knownCatalogEbOrFp := getBoolDefault pairs "known_catalog_eb_or_fp" false
    centroidMsigma := getOptInt pairs "centroid_msigma"
    tpfOffTargetFlag := getBoolDefault pairs "tpf_off_target_flag" false
    tpfCentroidMsigma := getOptInt pairs "tpf_centroid_msigma"
    deepVettingEnabled := getBoolDefault pairs "deep_vetting_enabled" true
    gate2InjectionPassed := getOptBool pairs "gate2_injection_passed" }

private def escapeJsonChar (c : Char) : String :=
  match c with
  | '"' => "\\\""
  | '\\' => "\\\\"
  | '\n' => "\\n"
  | '\r' => "\\r"
  | '\t' => "\\t"
  | _ => String.singleton c

private def jsonStr (s : String) : String :=
  "\"" ++ String.join (s.toList.map escapeJsonChar) ++ "\""

private def jsonBool (b : Bool) : String :=
  if b then "true" else "false"

private def jsonStrList (xs : List String) : String :=
  "[" ++ String.intercalate "," (xs.map jsonStr) ++ "]"

private def theoremManifest : List String :=
  [ "AcdsoFormal.Astro.undiluted_depth_ge_observed"
  , "AcdsoFormal.Astro.companion_radius_sq_monotone_in_rstar"
  , "AcdsoFormal.Astro.neb_flux_ratio_lower_bound"
  , "AcdsoFormal.Astro.astroPromoteBool_iff_AstroPromotable"
  , "AcdsoFormal.Astro.missing_tpf_never_promoted"
  , "AcdsoFormal.Astro.missing_gate2_never_promoted"
  , "AcdsoFormal.Astro.off_target_tpf_never_promoted"
  , "AcdsoFormal.Astro.depth_over_cap_never_promoted"
  , "AcdsoFormal.Astro.giant_companion_never_promoted"
  , "AcdsoFormal.Astro.high_ruwe_never_promoted"
  , "AcdsoFormal.Astro.catalog_eb_never_promoted"
  , "AcdsoFormal.Astro.deep_unverified_radius_never_promoted"
  , "AcdsoFormal.Astro.refuted_dominates_promoted"
  ]

private def evaluateLine (line : String) : String :=
  let th := defaultThresholds
  match parseFlatJsonObject line with
  | none =>
      "{\"ok\":false,\"engine\":\"acdso.formal.lean4_astro_cert\",\"promoted\":false," ++
      "\"gate0_pass\":false,\"gate1_pass\":false,\"gate2_pass\":false," ++
      "\"failure_reasons\":[\"gate_lean:malformed_json_input\"]," ++
      "\"theorem_manifest\":" ++ jsonStrList theoremManifest ++ "}"
  | some pairs =>
      let spec := decodeCandidateSpec pairs
      let g0 := gate0Bool th spec
      let g1 := gate1Bool th spec
      let g2 := gate2Bool th spec
      let prom := astroPromoteBool th spec
      let reasons := astroFailureReasons th spec
      let undilField :=
        match spec.depthPpm with
        | some d => toString (undilutedDepthPpm d spec.dilutionMilli)
        | none => "null"
      "{\"ok\":true,\"engine\":\"acdso.formal.lean4_astro_cert\"," ++
      "\"promoted\":" ++ jsonBool prom ++ "," ++
      "\"gate0_pass\":" ++ jsonBool g0 ++ "," ++
      "\"gate1_pass\":" ++ jsonBool g1 ++ "," ++
      "\"gate2_pass\":" ++ jsonBool g2 ++ "," ++
      "\"undiluted_depth_ppm\":" ++ undilField ++ "," ++
      "\"failure_reasons\":" ++ jsonStrList reasons ++ "," ++
      "\"theorem_manifest\":" ++ jsonStrList theoremManifest ++ "}"

private def trimChars (cs : List Char) : List Char :=
  (skipWs (skipWs cs).reverse).reverse

private def splitLinesAux : List Char → List Char → List String → List String
  | [], cur, acc =>
      let t := trimChars cur.reverse
      let acc' := if t.isEmpty then acc else String.ofList t :: acc
      acc'.reverse
  | '\n' :: rest, cur, acc =>
      let t := trimChars cur.reverse
      let acc' := if t.isEmpty then acc else String.ofList t :: acc
      splitLinesAux rest [] acc'
  | c :: rest, cur, acc =>
      splitLinesAux rest (c :: cur) acc

def splitNonEmptyLines (raw : String) : List String :=
  splitLinesAux raw.toList [] []

end AcdsoFormal.AstroCertMain

def main (args : List String) : IO UInt32 := do
  if args.contains "--version" then
    IO.println "acdso_astro_cert 2.1.0 (Lean 4 AcdsoFormal.Astro)"
    return 0
  let stdin ← IO.getStdin
  let raw ← stdin.readToEnd
  let lines := AcdsoFormal.AstroCertMain.splitNonEmptyLines raw
  if lines.isEmpty then
    IO.println (AcdsoFormal.AstroCertMain.evaluateLine "")
    return 1
  for ln in lines do
    IO.println (AcdsoFormal.AstroCertMain.evaluateLine ln)
  return 0
