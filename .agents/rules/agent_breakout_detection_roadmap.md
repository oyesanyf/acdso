# Milestone 3 Roadmap: Agent Break-In & Break-Out Detection Layer

> Saved as the next major engineering milestone right after completing the MINERvA Tech Note, Pandera + Lean 4 ML proofs, and TESS bright-star planet hunting upgrades.

## Architectural Thesis
Adapt ACDSO's two proven scientific engines into an **observable-level behavioral break-in and break-out detection layer** sitting strictly *above* hard deterministic containment (AppContainer / Job Objects / Multi-Ring HMAC + Epoch Isolation — never replacing hard isolation):

1. **From MINERvA Multi-Universe Covariance & Migration Matrix Engine (`acdso.physics.covariance`, `acdso.physics.unfolding`):**
   - Treat agent capability/syscall/tool-call transitions across privilege rings as a structured migration/response matrix $R_{ij}$ and construct the full correlated empirical baseline covariance matrix $C_{ab}$ across normal operating regimes ("universes": benign tool workloads, prompt variations, load shifts).
   - Compute real-time correlated Mahalanobis / $\chi^2 = (d - m)^T C^{-1} (d - m)$ (both absolute and shape-only!) to detect subtle multi-step lateral-movement chains, privilege-escalation drift, or slow data-exfiltration anomalies that individual scalar thresholds miss.
2. **From TESS Multi-Sector Streaming Anomaly & Injection-Recovery Closure (`acdso.astro.detrend`, `acdso.astro.vetting`, `acdso.astro.deep_vetting`):**
   - Stream agent telemetry out-of-core with gap-safe baseline detrending and correlated red-noise (`SPN`) scoring to separate genuine periodic beaconing / C2 exfiltration dips or spikes from benign bursty workload noise.
   - Enforce **Gate 2 Red-Team Injection-Recovery Closure**: continuously inject synthetic break-in (prompt injection, credential probing, lateral sink writes) and break-out (sandbox escape attempts, unauthorized egress, epoch-stale message replay) trajectories into real benign telemetry streams and verify recovery completeness ($\ge 80\%$) and zero blind-spot drift before certifying detector updates.
3. **Formal + Runtime Contract Alignment (`acdso.schemas`, `lean/AcdsoFormal/`):**
   - Enforce strict Pandera schemas on security telemetry ledgers (`schema_mode="strict"`) and prove fail-closed containment/escalation monotonicity in zero-Mathlib Lean 4 (`AcdsoFormal`).
