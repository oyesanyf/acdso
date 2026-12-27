//! Native Rust numerical & streaming kernels for ACDSO.

pub mod contracts;
pub mod formal;
pub mod metrics;
pub mod pareto;
pub mod physics;
pub mod risk;
pub mod stream;

#[cfg(test)]
mod tests {
    use super::metrics::{
        concordance_index, davies_bouldin_score, ndcg_at_k_grouped, silhouette_score_euclidean,
    };
    use super::pareto::{dominates, knee_point_index, pareto_front_indices, CandidateMetrics};
    use super::risk::{compute_vif_numeric, pearson_corr_pairs};
    use super::stream::stream_profile_csv;

    #[test]
    fn test_pareto_front_and_knee_selection() {
        let dirs = [true, false, false, false, false, false];
        let objs = vec![
            vec![
                0.90,
                1.0_f64.ln_1p(),
                10.0_f64.ln_1p(),
                0.2_f64.ln_1p(),
                0.15,
                0.02,
            ],
            vec![
                0.85,
                2.0_f64.ln_1p(),
                20.0_f64.ln_1p(),
                0.5_f64.ln_1p(),
                0.25,
                0.05,
            ], // dominated
            vec![
                0.94,
                4.0_f64.ln_1p(),
                30.0_f64.ln_1p(),
                0.8_f64.ln_1p(),
                0.18,
                0.03,
            ],
            vec![
                0.80,
                0.1_f64.ln_1p(),
                2.0_f64.ln_1p(),
                0.05_f64.ln_1p(),
                0.10,
                0.01,
            ],
        ];
        assert!(dominates(&objs[0], &objs[1], &dirs));
        let front_idx = pareto_front_indices(&objs, &dirs);
        assert_eq!(front_idx, vec![0, 2, 3]);

        let front = vec![
            CandidateMetrics {
                name: "balanced_mid".into(),
                metric: 0.91,
                train_time_s: 8.0,
                peak_mem_mb: 60.0,
                latency_ms_per_row: 1.5,
                risk_penalty: 0.18,
                robustness_drop: 0.04,
            },
            CandidateMetrics {
                name: "heavy_top".into(),
                metric: 0.94,
                train_time_s: 40.0,
                peak_mem_mb: 300.0,
                latency_ms_per_row: 8.0,
                risk_penalty: 0.45,
                robustness_drop: 0.15,
            },
            CandidateMetrics {
                name: "tiny_fast".into(),
                metric: 0.80,
                train_time_s: 0.05,
                peak_mem_mb: 1.0,
                latency_ms_per_row: 0.01,
                risk_penalty: 0.05,
                robustness_drop: 0.01,
            },
        ];
        let best_bal = knee_point_index(&front, "balanced").unwrap();
        assert_eq!(front[best_bal].name, "balanced_mid");
        let best_acc = knee_point_index(&front, "accuracy").unwrap();
        assert_eq!(front[best_acc].name, "heavy_top");
        let best_spd = knee_point_index(&front, "speed").unwrap();
        assert_eq!(front[best_spd].name, "tiny_fast");
    }

    #[test]
    fn test_vif_detects_multicollinearity() {
        // Col 2 = 2 * Col 0 + tiny noise -> high VIF
        let n = 100;
        let mut data = Vec::with_capacity(n * 3);
        for i in 0..n {
            let x0 = (i as f64) * 0.1;
            let x1 = ((i * 7) % 19) as f64;
            let x2 = 2.0 * x0 + if i % 2 == 0 { 1e-3 } else { -1e-3 };
            data.push(x0);
            data.push(x1);
            data.push(x2);
        }
        let (vif_max, vifs, high) = compute_vif_numeric(&data, n, 3);
        assert!(vif_max > 100.0, "expected high VIF, got {vif_max}");
        assert_eq!(vifs.len(), 3);
        assert!(high.contains(&0) && high.contains(&2));
        let pairs = pearson_corr_pairs(&data, n, 3, 0.95);
        assert_eq!(pairs.len(), 1);
        assert_eq!((pairs[0].0, pairs[0].1), (0, 2));
    }

    #[test]
    fn test_concordance_ndcg_and_clustering_metrics() {
        // Perfect survival ranking: higher risk -> earlier event time
        let times = [1.0, 2.0, 3.0, 4.0, 5.0];
        let scores = [5.0, 4.0, 3.0, 2.0, 1.0];
        let events = [1, 1, 0, 1, 1];
        let c_idx = concordance_index(&times, &scores, &events);
        assert!((c_idx - 1.0).abs() < 1e-12);

        // All censored -> 0.5
        assert!((concordance_index(&times, &scores, &[0, 0, 0, 0, 0]) - 0.5).abs() < 1e-12);

        // Perfect grouped NDCG@2
        let rel = [3.0, 2.0, 0.0, 2.0, 0.0];
        let pred = [0.9, 0.5, 0.1, 0.8, 0.2];
        let groups = [1, 1, 1, 2, 2];
        let ndcg = ndcg_at_k_grouped(&rel, &pred, Some(&groups), Some(2));
        assert!((ndcg - 1.0).abs() < 1e-12);

        // Two well-separated clusters
        let pts = [
            0.0, 0.0, 0.1, 0.1, -0.1, 0.05, 10.0, 10.0, 10.1, 9.9, 9.95, 10.05,
        ];
        let labels = [0, 0, 0, 1, 1, 1];
        let sil = silhouette_score_euclidean(&pts, 6, 2, &labels).unwrap();
        assert!(sil > 0.95);
        let db = davies_bouldin_score(&pts, 6, 2, &labels).unwrap();
        assert!(db < 0.05);
    }

    #[test]
    fn test_stream_profile_csv_bounded_memory() {
        let tmp = std::env::temp_dir().join("acdso_core_rs_stream_test.csv");
        let mut content = String::from("x,cat\n");
        for i in 1..=200 {
            let cat = if i % 2 == 0 { "A" } else { "B" };
            if i == 10 {
                content.push_str(&format!(",{cat}\n"));
            } else {
                content.push_str(&format!("{i},{cat}\n"));
            }
        }
        std::fs::write(&tmp, content).unwrap();
        let prof = stream_profile_csv(tmp.to_str().unwrap(), 65536).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(prof.rows, 200);
        assert_eq!(prof.cols, 2);
        assert_eq!(prof.columns[0].missing_count, 1);
        assert!(prof.columns[0].inferred_numeric);
        assert_eq!(prof.columns[0].min, Some(1.0));
        assert_eq!(prof.columns[0].max, Some(200.0));
        assert!(!prof.columns[1].inferred_numeric);
        assert_eq!(prof.columns[1].n_unique_approx, 2);
    }
}
