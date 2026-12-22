"""Root pytest configuration ensuring anonymized synthetic sample CSVs exist on clean checkouts.

On local developer workstations where `uploads/` already contains sample datasets,
existing files are left completely untouched. On clean CI runners (where gitignored
`uploads/` is empty), deterministic anonymized fixtures matching the exact expected
schemas and row counts are materialized before test collection so all cross-OS CI
suites pass hermetically without committing any private datasets to git.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
UPLOADS_DIR = REPO_ROOT / "uploads"


def _write_tips_fixture(path: Path) -> None:
    rng = np.random.RandomState(42)
    n = 244
    total_bills = np.round(rng.uniform(7.5, 48.5, size=n), 2)
    tips = np.round(np.clip(0.145 * total_bills + rng.normal(0.35, 0.55, size=n), 1.0, 10.0), 2)
    sexes = rng.choice(["Male", "Female"], size=n, p=[0.64, 0.36])
    smokers = rng.choice(["No", "Yes"], size=n, p=[0.62, 0.38])
    days = rng.choice(["Thur", "Fri", "Sat", "Sun"], size=n, p=[0.25, 0.08, 0.36, 0.31])
    times = np.where(np.isin(days, ["Sat", "Sun"]), "Dinner", rng.choice(["Lunch", "Dinner"], size=n, p=[0.75, 0.25]))
    sizes = np.clip(np.round(total_bills / 8.5 + rng.normal(0.0, 0.6, size=n)).astype(int), 1, 6)

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["total_bill", "tip", "sex", "smoker", "day", "time", "size"])
        for i in range(n):
            w.writerow([
                f"{total_bills[i]:.2f}",
                f"{tips[i]:.2f}",
                sexes[i],
                smokers[i],
                days[i],
                times[i],
                int(sizes[i]),
            ])


def _write_scratch_domains_fixture(path: Path) -> None:
    rng = np.random.RandomState(7)
    n = 200
    endpoints = ["auth", "router", "telemetry", "websocket", "cdn"]
    req_vol = rng.randint(500, 10000, size=n)
    user_spread = rng.randint(20, 500, size=n)
    ep_types = rng.choice(endpoints, size=n)
    sim_scores = rng.uniform(0.05, 0.99, size=n)
    logits = 4.0 * (sim_scores - 0.52) + 0.00015 * (req_vol - 5000) + rng.normal(0.0, 0.4, size=n)
    labels = np.where(logits >= 0.0, "known_ai", "unknown")

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["domain", "request_volume", "user_spread", "endpoint_type", "similarity_score", "ai_provider_label"])
        for i in range(n):
            w.writerow([
                f"svc{i}.example.com",
                int(req_vol[i]),
                int(user_spread[i]),
                ep_types[i],
                f"{sim_scores[i]:.16f}",
                labels[i],
            ])


def _write_jfrog_fixture(path: Path) -> None:
    rng = np.random.RandomState(2026)
    n = 4135
    months = [
        "2025-08", "2025-09", "2025-10", "2025-11", "2025-12",
        "2026-01", "2026-02", "2026-03", "2026-04", "2026-05",
        "2026-06", "2026-07", "2026-08",
    ]
    users = [f"svc-user-{i:03d}" for i in range(1, 169)]
    repo_types = ["local", "remote", "virtual"]
    services = ["Artifactory", "Xray"]
    actions = ["download", "upload"]
    repos = [
        "demo-docker-cache",
        "demo-pypi-cache",
        "demo-npm-cache",
        "demo-maven-cache",
        "demo-go-local",
        "demo-helm-cache",
    ]

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "Date",
            "User",
            "Repository Type",
            "Service",
            "Action",
            "Repository",
            "JPD",
            "Total Data Transfer (B)",
            "Number Of Files Transferred",
        ])
        for idx in range(n):
            m_idx = idx % len(months)
            date_str = months[m_idx]
            user = users[idx % len(users)]
            repo_type = repo_types[idx % len(repo_types)]
            service = services[0] if (idx % 5) != 0 else services[1]
            # Guarantee every month has abundant "download" rows plus some "upload" rows
            action = "download" if (idx % 4) != 3 else "upload"
            repo = repos[idx % len(repos)]
            trend = 1.0 + 0.04 * m_idx
            n_files = int(rng.randint(50, 80000))
            total_bytes = float(round((n_files * rng.uniform(5e4, 2.5e6)) * trend, 2))
            w.writerow([
                date_str,
                user,
                repo_type,
                service,
                action,
                repo,
                "demo-jpd",
                f"{total_bytes:.2f}",
                n_files,
            ])


def _ensure_ci_sample_datasets() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    builders = (
        (UPLOADS_DIR / "tips_0cccb3b1499e.csv", _write_tips_fixture),
        (UPLOADS_DIR / "scratch_domains_92b347bb484a.csv", _write_scratch_domains_fixture),
        (UPLOADS_DIR / "yearJFrog-data-transfer-20250821-20260814_146d8b6117aa.csv", _write_jfrog_fixture),
    )
    for target, builder in builders:
        if not target.is_file():
            builder(target)


def pytest_configure(config: pytest.Config) -> None:
    """Materialize anonymized sample CSV fixtures when absent on clean CI runners."""
    _ensure_ci_sample_datasets()
