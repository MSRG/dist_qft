"""Reproducible experiment runner for non-core QFT cross-transpiler experiments."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from partitioner_experiments.noncore_exploration.circuits import (
    SEED,
    VARIANTS,
    build_transpiled_pair,
    get_core_qft_pytket,
    get_core_qft_qiskit,
    run_pitfall_audit,
)
from partitioner_experiments.noncore_exploration.partitioners import (
    FRAMEWORK_OF,
    METHODS,
    analytical_detached_gate_noncore,
    analytical_gate_packed_noncore,
    analytical_linear_topology,
    analytical_two_phase,
    load_core_baselines,
    run_partitioner,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
AUDITS_RESULTS_DIR = BASE_DIR / "audits" / "results"

CSV_FIELDNAMES = [
    "exp",
    "suite",
    "num_partitions",
    "qpu_size",
    "num_qubits",
    "variant",
    "source_transpiler",
    "method",
    "framework",
    "seed",
    "pythonhashseed",
    "two_qubit_gates",
    "one_qubit_gates",
    "circuit_depth",
    "cost_pre",
    "cost_post",
    "extract_status",
    "duration",
    "duration_fixing",
    "detached_count",
    "core_pre",
    "core_post",
    "core_cross_qpu_swap_pairs",
    "core_extra_swap_ebits",
    "core_placement_final",
    "core_plus_extra_pre",
    "core_plus_extra_post",
    "core_plus_half_n_pre",
    "core_plus_half_n_post",
    "delta_pre",
    "delta_post",
    "beats_core_pre",
    "beats_core_post",
    "delta_half_n_pre",
    "delta_half_n_post",
    "beats_core_half_n_pre",
    "beats_core_half_n_post",
    "analytical_gate_packed_noncore",
    "analytical_detached_gate_noncore",
    "analytical_two_phase_lb",
    "analytical_two_phase_ub",
    "analytical_linear_topology",
    "colocated_swap_pairs",
    "colocated_swap_pairs_init",
    "colocated_swap_pairs_final",
    "total_swap_pairs",
    "swap_colocation_frac",
    "merged_qft_swap_hyperedges",
    "placement_init",
    "placement_final",
]

DEFAULT_MULTI_SEEDS = (56426435, 123456, 987654, 246810, 135791)

CORE_CSV_FIELDNAMES = [
    "suite",
    "num_partitions",
    "qpu_size",
    "num_qubits",
    "method",
    "framework",
    "seed",
    "pythonhashseed",
    "core_pre",
    "core_post",
    "colocated_swap_pairs_init",
    "colocated_swap_pairs_final",
    "cross_qpu_swap_pairs",
    "extra_swap_ebits",
    "core_plus_extra_pre",
    "core_plus_extra_post",
    "placement_init",
    "placement_final",
    "extract_status",
    "duration",
    "duration_fixing",
    "detached_count",
]

SUMMARY_CSV_FIELDNAMES = [
    "suite",
    "num_partitions",
    "qpu_size",
    "num_qubits",
    "variant",
    "source_transpiler",
    "method",
    "framework",
    "num_runs",
    "valid_pre_runs",
    "valid_post_runs",
    "valid_core_pre_runs",
    "valid_core_post_runs",
    "seeds",
    "cost_pre_mean",
    "cost_pre_std",
    "cost_pre_min",
    "cost_pre_max",
    "cost_post_mean",
    "cost_post_std",
    "cost_post_min",
    "cost_post_max",
    "core_pre",
    "core_pre_mean",
    "core_pre_std",
    "core_pre_min",
    "core_pre_max",
    "core_post",
    "core_post_mean",
    "core_post_std",
    "core_post_min",
    "core_post_max",
    "core_extra_swap_ebits_mean",
    "core_extra_swap_ebits_min",
    "core_extra_swap_ebits_max",
    "core_plus_extra_pre",
    "core_plus_extra_pre_mean",
    "core_plus_extra_pre_std",
    "core_plus_extra_pre_min",
    "core_plus_extra_pre_max",
    "core_plus_extra_post",
    "core_plus_extra_post_mean",
    "core_plus_extra_post_std",
    "core_plus_extra_post_min",
    "core_plus_extra_post_max",
    "core_plus_half_n_pre",
    "core_plus_half_n_pre_mean",
    "core_plus_half_n_pre_min",
    "core_plus_half_n_post",
    "core_plus_half_n_post_mean",
    "core_plus_half_n_post_min",
    "delta_pre_mean",
    "delta_pre_min",
    "delta_post_mean",
    "delta_post_min",
    "beats_core_pre_mean",
    "beats_core_pre_min",
    "beats_core_post_mean",
    "beats_core_post_min",
    "wins_pre_count",
    "wins_post_count",
    "delta_half_n_pre_mean",
    "delta_half_n_pre_min",
    "delta_half_n_post_mean",
    "delta_half_n_post_min",
    "beats_core_half_n_pre_mean",
    "beats_core_half_n_pre_min",
    "beats_core_half_n_post_mean",
    "beats_core_half_n_post_min",
    "wins_half_n_pre_count",
    "wins_half_n_post_count",
    "analytical_gate_packed_noncore",
    "analytical_detached_gate_noncore",
    "analytical_two_phase_lb",
    "analytical_two_phase_ub",
    "analytical_linear_topology",
    "swap_colocation_frac_mean",
    "swap_colocation_frac_min",
    "swap_colocation_frac_max",
    "merged_qft_swap_hyperedges_mean",
    "duration_mean",
    "duration_fixing_mean",
    "non_ok_statuses",
]


def _ensure_pythonhashseed(seed: int) -> None:
    """Re-exec with PYTHONHASHSEED=seed if current process hash seed differs."""
    cur = os.environ.get("PYTHONHASHSEED")
    if cur != str(seed):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = str(seed)
        env.setdefault("XDG_CONFIG_HOME", "/tmp")
        os.execvpe(sys.executable, [sys.executable, *sys.argv], env)


def _lookup_baseline(
    baselines: dict[tuple, dict[str, Any]],
    suite: str,
    m: int,
    n: int,
    method: str,
    seed: int | None = None,
) -> dict[str, Any]:
    """Lookup matched (suite, m, n, method, seed) baseline, falling back to (suite, m, n, method)."""
    if seed is not None and (suite, m, n, method, seed) in baselines:
        return baselines[(suite, m, n, method, seed)]
    return baselines.get((suite, m, n, method), {})


def _make_row(
    exp_name: str,
    suite: str,
    m: int,
    qpu_size: int,
    n: int,
    variant: str,
    stats: dict[str, Any],
    method: str,
    seed: int,
    res: dict[str, Any],
    baselines: dict[tuple, dict[str, Any]],
) -> dict[str, Any]:
    qpu_sizes = [qpu_size] * m
    half_n = n // 2
    base = _lookup_baseline(baselines, suite, m, n, method, seed=seed)
    core_pre = base.get("core_pre")
    core_post = base.get("core_post")
    core_cross = base.get("cross_qpu_swap_pairs")
    core_extra = base.get("extra_swap_ebits")
    core_pl_final = base.get("placement_final")
    core_plus_extra_pre = base.get("core_plus_extra_pre")
    if core_plus_extra_pre is None and core_pre is not None and core_extra is not None:
        core_plus_extra_pre = core_pre + core_extra
    core_plus_extra_post = base.get("core_plus_extra_post")
    if core_plus_extra_post is None and core_post is not None and core_extra is not None:
        core_plus_extra_post = core_post + core_extra
    core_plus_pre = core_pre + half_n if core_pre is not None else None
    core_plus_post = core_post + half_n if core_post is not None else None

    cost_pre = res["cost_pre"]
    cost_post = res["cost_post"]
    delta_pre = (
        cost_pre - core_plus_extra_pre
        if (cost_pre is not None and core_plus_extra_pre is not None)
        else None
    )
    delta_post = (
        cost_post - core_plus_extra_post
        if (cost_post is not None and core_plus_extra_post is not None)
        else None
    )
    delta_half_n_pre = (
        cost_pre - core_plus_pre
        if (cost_pre is not None and core_plus_pre is not None)
        else None
    )
    delta_half_n_post = (
        cost_post - core_plus_post
        if (cost_post is not None and core_plus_post is not None)
        else None
    )

    framework = FRAMEWORK_OF[method]
    ops = stats["qiskit_ops"] if framework == "disqco" else stats["pytket_ops"]
    one_q = (
        ops.get("u", 0)
        if framework == "disqco"
        else ops.get("H", 0) + ops.get("Rz", 0)
    )
    depth = stats["qiskit_depth"] if framework == "disqco" else stats["pytket_depth"]
    meta = res["metadata"]
    tp_lb, tp_ub = analytical_two_phase(qpu_sizes)

    return {
        "exp": exp_name,
        "suite": suite,
        "num_partitions": m,
        "qpu_size": qpu_size,
        "num_qubits": n,
        "variant": variant,
        "source_transpiler": stats["source_transpiler"],
        "method": method,
        "framework": framework,
        "seed": seed,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
        "two_qubit_gates": stats["two_qubit_gates"],
        "one_qubit_gates": one_q,
        "circuit_depth": depth,
        "cost_pre": "" if cost_pre is None else cost_pre,
        "cost_post": "" if cost_post is None else cost_post,
        "extract_status": res["extract_status"],
        "duration": round(res["duration"], 6),
        "duration_fixing": round(res["duration_fixing"], 6),
        "detached_count": res["detached_count"],
        "core_pre": "" if core_pre is None else core_pre,
        "core_post": "" if core_post is None else core_post,
        "core_cross_qpu_swap_pairs": "" if core_cross is None else core_cross,
        "core_extra_swap_ebits": "" if core_extra is None else core_extra,
        "core_placement_final": (
            ""
            if core_pl_final is None
            else (core_pl_final if isinstance(core_pl_final, str) else json.dumps(core_pl_final))
        ),
        "core_plus_extra_pre": "" if core_plus_extra_pre is None else core_plus_extra_pre,
        "core_plus_extra_post": "" if core_plus_extra_post is None else core_plus_extra_post,
        "core_plus_half_n_pre": "" if core_plus_pre is None else core_plus_pre,
        "core_plus_half_n_post": "" if core_plus_post is None else core_plus_post,
        "delta_pre": "" if delta_pre is None else delta_pre,
        "delta_post": "" if delta_post is None else delta_post,
        "beats_core_pre": "" if delta_pre is None else (delta_pre < 0),
        "beats_core_post": "" if delta_post is None else (delta_post < 0),
        "delta_half_n_pre": "" if delta_half_n_pre is None else delta_half_n_pre,
        "delta_half_n_post": "" if delta_half_n_post is None else delta_half_n_post,
        "beats_core_half_n_pre": "" if delta_half_n_pre is None else (delta_half_n_pre < 0),
        "beats_core_half_n_post": "" if delta_half_n_post is None else (delta_half_n_post < 0),
        "analytical_gate_packed_noncore": analytical_gate_packed_noncore(qpu_sizes),
        "analytical_detached_gate_noncore": analytical_detached_gate_noncore(qpu_sizes),
        "analytical_two_phase_lb": tp_lb,
        "analytical_two_phase_ub": tp_ub,
        "analytical_linear_topology": analytical_linear_topology(qpu_sizes),
        "colocated_swap_pairs": meta.get("colocated_swap_pairs", ""),
        "colocated_swap_pairs_init": meta.get("colocated_swap_pairs_init", ""),
        "colocated_swap_pairs_final": meta.get("colocated_swap_pairs_final", ""),
        "total_swap_pairs": meta.get("total_swap_pairs", ""),
        "swap_colocation_frac": round(meta.get("swap_colocation_frac", 0.0), 6),
        "merged_qft_swap_hyperedges": meta.get("merged_qft_swap_hyperedges", 0),
        "placement_init": json.dumps(meta.get("placement_init", [])),
        "placement_final": json.dumps(meta.get("placement_final", [])),
    }


def _reattach_suite_baseline(
    existing_row: dict[str, Any],
    exp_name: str,
    suite: str,
    baselines: dict[tuple, dict[str, Any]],
) -> dict[str, Any]:
    """Reuse partitioner output from an identical (m, n, variant, method, seed) run for another suite."""
    row = dict(existing_row)
    m = int(row["num_partitions"])
    n = int(row["num_qubits"])
    method = row["method"]
    seed = int(row["seed"])
    half_n = n // 2
    base = _lookup_baseline(baselines, suite, m, n, method, seed=seed)
    core_pre = base.get("core_pre")
    core_post = base.get("core_post")
    core_cross = base.get("cross_qpu_swap_pairs")
    core_extra = base.get("extra_swap_ebits")
    core_pl_final = base.get("placement_final")
    core_plus_extra_pre = base.get("core_plus_extra_pre")
    if core_plus_extra_pre is None and core_pre is not None and core_extra is not None:
        core_plus_extra_pre = core_pre + core_extra
    core_plus_extra_post = base.get("core_plus_extra_post")
    if core_plus_extra_post is None and core_post is not None and core_extra is not None:
        core_plus_extra_post = core_post + core_extra
    core_plus_pre = core_pre + half_n if core_pre is not None else None
    core_plus_post = core_post + half_n if core_post is not None else None
    cost_pre = int(row["cost_pre"]) if str(row["cost_pre"]) != "" else None
    cost_post = int(row["cost_post"]) if str(row["cost_post"]) != "" else None
    delta_pre = (
        cost_pre - core_plus_extra_pre
        if (cost_pre is not None and core_plus_extra_pre is not None)
        else None
    )
    delta_post = (
        cost_post - core_plus_extra_post
        if (cost_post is not None and core_plus_extra_post is not None)
        else None
    )
    delta_half_n_pre = (
        cost_pre - core_plus_pre
        if (cost_pre is not None and core_plus_pre is not None)
        else None
    )
    delta_half_n_post = (
        cost_post - core_plus_post
        if (cost_post is not None and core_plus_post is not None)
        else None
    )
    row["exp"] = exp_name
    row["suite"] = suite
    row["core_pre"] = "" if core_pre is None else core_pre
    row["core_post"] = "" if core_post is None else core_post
    row["core_cross_qpu_swap_pairs"] = "" if core_cross is None else core_cross
    row["core_extra_swap_ebits"] = "" if core_extra is None else core_extra
    row["core_placement_final"] = (
        ""
        if core_pl_final is None
        else (core_pl_final if isinstance(core_pl_final, str) else json.dumps(core_pl_final))
    )
    row["core_plus_extra_pre"] = "" if core_plus_extra_pre is None else core_plus_extra_pre
    row["core_plus_extra_post"] = "" if core_plus_extra_post is None else core_plus_extra_post
    row["core_plus_half_n_pre"] = "" if core_plus_pre is None else core_plus_pre
    row["core_plus_half_n_post"] = "" if core_plus_post is None else core_plus_post
    row["delta_pre"] = "" if delta_pre is None else delta_pre
    row["delta_post"] = "" if delta_post is None else delta_post
    row["beats_core_pre"] = "" if delta_pre is None else (delta_pre < 0)
    row["beats_core_post"] = "" if delta_post is None else (delta_post < 0)
    row["delta_half_n_pre"] = "" if delta_half_n_pre is None else delta_half_n_pre
    row["delta_half_n_post"] = "" if delta_half_n_post is None else delta_half_n_post
    row["beats_core_half_n_pre"] = "" if delta_half_n_pre is None else (delta_half_n_pre < 0)
    row["beats_core_half_n_post"] = "" if delta_half_n_post is None else (delta_half_n_post < 0)
    return row


def _load_existing_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _write_core_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CORE_CSV_FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _sort_core_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    m_order = {m: i for i, m in enumerate(METHODS)}
    return sorted(
        rows,
        key=lambda r: (
            0 if r["suite"] == "few_qpus" else 1,
            int(r["num_partitions"]),
            int(r["num_qubits"]),
            m_order.get(r["method"], 99),
            int(r["seed"]),
        ),
    )


def load_matched_core_baselines(
    path: Path | None = None,
) -> dict[tuple[str, int, int, str, int], dict[str, Any]]:
    """Load matched per-seed core QFT baselines from exp2_core_baselines.csv."""
    csv_path = path if path is not None else (RESULTS_DIR / "exp2_core_baselines.csv")
    out: dict[tuple[str, int, int, str, int], dict[str, Any]] = {}
    for r in _load_existing_csv(csv_path):
        key = (
            r["suite"],
            int(r["num_partitions"]),
            int(r["num_qubits"]),
            r["method"],
            int(r["seed"]),
        )
        core_pre = int(r["core_pre"]) if r.get("core_pre", "") != "" else None
        core_post = int(r["core_post"]) if r.get("core_post", "") != "" else None
        cross_qpu = (
            int(r["cross_qpu_swap_pairs"])
            if r.get("cross_qpu_swap_pairs", "") != ""
            else None
        )
        extra_ebits = (
            int(r["extra_swap_ebits"])
            if r.get("extra_swap_ebits", "") != ""
            else None
        )
        cpe_pre = (
            int(r["core_plus_extra_pre"])
            if r.get("core_plus_extra_pre", "") != ""
            else (
                core_pre + extra_ebits
                if (core_pre is not None and extra_ebits is not None)
                else None
            )
        )
        cpe_post = (
            int(r["core_plus_extra_post"])
            if r.get("core_plus_extra_post", "") != ""
            else (
                core_post + extra_ebits
                if (core_post is not None and extra_ebits is not None)
                else None
            )
        )
        out[key] = {
            "core_pre": core_pre,
            "core_post": core_post,
            "colocated_swap_pairs_init": (
                int(r["colocated_swap_pairs_init"])
                if r.get("colocated_swap_pairs_init", "") != ""
                else None
            ),
            "colocated_swap_pairs_final": (
                int(r["colocated_swap_pairs_final"])
                if r.get("colocated_swap_pairs_final", "") != ""
                else None
            ),
            "cross_qpu_swap_pairs": cross_qpu,
            "extra_swap_ebits": extra_ebits,
            "core_plus_extra_pre": cpe_pre,
            "core_plus_extra_post": cpe_post,
            "placement_init": r.get("placement_init", ""),
            "placement_final": r.get("placement_final", ""),
            "extract_status": r.get("extract_status", "ok"),
            "duration": float(r["duration"]) if r.get("duration", "") != "" else 0.0,
            "duration_fixing": float(r["duration_fixing"]) if r.get("duration_fixing", "") != "" else 0.0,
            "detached_count": int(r["detached_count"]) if r.get("detached_count", "") != "" else 0,
        }
    return out


def _run_core_worker_job(job_json: str) -> None:
    """Execute one or more methods on core QFT for a single (suite, m, n, seed) in isolation."""
    job = json.loads(job_json)
    suite = job["suite"]
    m = int(job["m"])
    qpu_size = int(job["qpu_size"])
    n = int(job["n"])
    methods = job["methods"]
    seed = int(job["seed"])
    extract_timeout = job.get("extract_timeout")

    qc_core = get_core_qft_qiskit(n)
    tk_core = get_core_qft_pytket(n)
    qpu_sizes = [qpu_size] * m
    rows = []
    for method in methods:
        res = run_partitioner(
            method,
            qc_core,
            tk_core,
            qpu_sizes,
            seed=seed,
            extract_timeout=extract_timeout,
        )
        meta = res.get("metadata", {})
        pl_init = meta.get("placement_init")
        pl_final = res.get("placement_final")
        rows.append(
            {
                "suite": suite,
                "num_partitions": m,
                "qpu_size": qpu_size,
                "num_qubits": n,
                "method": method,
                "framework": FRAMEWORK_OF[method],
                "seed": seed,
                "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
                "core_pre": "" if res["cost_pre"] is None else res["cost_pre"],
                "core_post": "" if res["cost_post"] is None else res["cost_post"],
                "colocated_swap_pairs_init": (
                    ""
                    if meta.get("colocated_swap_pairs_init") is None
                    else meta["colocated_swap_pairs_init"]
                ),
                "colocated_swap_pairs_final": (
                    ""
                    if meta.get("colocated_swap_pairs_final") is None
                    else meta["colocated_swap_pairs_final"]
                ),
                "cross_qpu_swap_pairs": (
                    "" if res["cross_qpu_swap_pairs"] is None else res["cross_qpu_swap_pairs"]
                ),
                "extra_swap_ebits": (
                    "" if res["extra_swap_ebits"] is None else res["extra_swap_ebits"]
                ),
                "core_plus_extra_pre": (
                    "" if res["cost_pre_plus_extra"] is None else res["cost_pre_plus_extra"]
                ),
                "core_plus_extra_post": (
                    "" if res["cost_post_plus_extra"] is None else res["cost_post_plus_extra"]
                ),
                "placement_init": "" if pl_init is None else json.dumps(pl_init),
                "placement_final": "" if pl_final is None else json.dumps(pl_final),
                "extract_status": res["extract_status"],
                "duration": round(res["duration"], 6),
                "duration_fixing": round(res["duration_fixing"], 6),
                "detached_count": res["detached_count"],
            }
        )
    print("__CORE_ROWS_START__")
    print(json.dumps(rows))


def _dispatch_core_worker_subprocess(job: dict[str, Any]) -> list[dict[str, Any]]:
    seed = int(job["seed"])
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    env["XDG_CONFIG_HOME"] = "/tmp"
    env.setdefault("MPLCONFIGDIR", "/tmp")
    env.setdefault("MPLCONFIGDIR", "/tmp")
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "partitioner_experiments.noncore_exploration.run_experiments",
                "--core-worker-job",
                json.dumps(job),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Core worker failed for job {job}: returncode={exc.returncode}\n"
            f"STDOUT:\n{exc.stdout}\nSTDERR:\n{exc.stderr}"
        ) from exc
    marker = "__CORE_ROWS_START__\n"
    idx = proc.stdout.index(marker) + len(marker)
    return json.loads(proc.stdout[idx:].strip())


def run_core_baselines(
    seeds: list[int],
    extract_timeout: float,
    workers: int = 4,
    resume: bool = False,
) -> dict[tuple[str, int, int, str, int], dict[str, Any]]:
    """Run matched multi-seed core QFT baselines across all Exp 2 configs."""
    print(
        f"[Core Baselines] Running matched multi-seed core QFT baselines "
        f"(n=8..48, seeds={seeds}, workers={workers})..."
    )
    out_path = RESULTS_DIR / "exp2_core_baselines.csv"
    rows: list[dict[str, Any]] = _load_existing_csv(out_path) if resume else []
    seed_set = set(seeds)
    # Keep only rows belonging to the requested seed set that already have the
    # final-layout readout and extra SWAP cost (or had a partitioner error).
    rows = [
        r
        for r in rows
        if int(r["seed"]) in seed_set
        and (
            (r.get("placement_final", "") != "" and r.get("extra_swap_ebits", "") != "")
            or r.get("extract_status") == "partitioner_error"
        )
    ]
    done_keys = {
        (r["suite"], int(r["num_partitions"]), int(r["num_qubits"]), r["method"], int(r["seed"]))
        for r in rows
    }
    phys_cache: dict[tuple[int, int, str, int], dict[str, Any]] = {
        (int(r["num_partitions"]), int(r["num_qubits"]), r["method"], int(r["seed"])): r
        for r in rows
    }

    configs: list[tuple[str, int, int, int]] = []
    for m in (2, 4):
        for n in (8, 16, 24, 32, 40, 48):
            configs.append(("few_qpus", m, n // m, n))
    for m in (2, 3, 4, 5, 6):
        configs.append(("many_qpus", m, 8, m * 8))

    pending_jobs: list[dict[str, Any]] = []
    duplicate_suites: list[tuple[str, int, int, int, str, int]] = []
    seen_phys_jobs: set[tuple[int, int, str, int]] = set()

    for seed in seeds:
        for suite, m, qpu_size, n in configs:
            timeout_for_n = extract_timeout if n >= 32 else None
            for method in METHODS:
                key = (suite, m, n, method, seed)
                if key in done_keys:
                    continue
                phys_key = (m, n, method, seed)
                if phys_key in phys_cache:
                    alias = dict(phys_cache[phys_key])
                    alias["suite"] = suite
                    rows.append(alias)
                    done_keys.add(key)
                    continue
                if phys_key in seen_phys_jobs:
                    duplicate_suites.append((suite, m, qpu_size, n, method, seed))
                    continue
                seen_phys_jobs.add(phys_key)
                pending_jobs.append(
                    {
                        "suite": suite,
                        "m": m,
                        "qpu_size": qpu_size,
                        "n": n,
                        "methods": [method],
                        "seed": seed,
                        "extract_timeout": timeout_for_n,
                    }
                )

    method_weight = {
        "GCP-S": 7,
        "GCP-E": 6,
        "PYTKET_PHE": 5,
        "PYTKET_PE": 4,
        "PYTKET_AESD": 3,
        "MLFM_R": 2,
        "FGP-rOEE": 1,
    }
    pending_jobs.sort(
        key=lambda j: (j["n"], method_weight.get(j["methods"][0], 0), j["m"]),
        reverse=True,
    )

    rows = _sort_core_rows(rows)
    _write_core_csv_rows(out_path, rows)
    print(
        f"  [Core] Reused {len(rows)} cached rows; {len(pending_jobs)} worker jobs to run "
        f"({len(duplicate_suites)} cross-suite aliases).",
        flush=True,
    )

    total_jobs = len(pending_jobs)
    t_start = time.time()
    if pending_jobs:
        if workers <= 1:
            for done_cnt, job in enumerate(pending_jobs, start=1):
                new_rows = _dispatch_core_worker_subprocess(job)
                for row in new_rows:
                    rows.append(row)
                    phys_cache[(int(row["num_partitions"]), int(row["num_qubits"]), row["method"], int(row["seed"]))] = row
                    print(
                        f"  [Core {done_cnt}/{total_jobs}] seed={row['seed']} {row['suite']} "
                        f"m={row['num_partitions']} n={row['num_qubits']} {row['method']:12s} "
                        f"pre={row['core_pre']} post={row['core_post']} extra={row['extra_swap_ebits']} "
                        f"core+extra={row['core_plus_extra_pre']}/{row['core_plus_extra_post']} "
                        f"status={row['extract_status']} t={row['duration']}s+{row['duration_fixing']}s",
                        flush=True,
                    )
                _write_core_csv_rows(out_path, _sort_core_rows(rows))
        else:
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                future_to_job = {
                    pool.submit(_dispatch_core_worker_subprocess, job): job
                    for job in pending_jobs
                }
                done_cnt = 0
                for fut in as_completed(future_to_job):
                    done_cnt += 1
                    new_rows = fut.result()
                    for row in new_rows:
                        rows.append(row)
                        phys_cache[(int(row["num_partitions"]), int(row["num_qubits"]), row["method"], int(row["seed"]))] = row
                        elapsed = time.time() - t_start
                        print(
                            f"  [Core {done_cnt}/{total_jobs} | {elapsed/60:.1f}m] seed={row['seed']} "
                            f"{row['suite']} m={row['num_partitions']} n={row['num_qubits']} "
                            f"{row['method']:12s} pre={row['core_pre']} post={row['core_post']} "
                            f"extra={row['extra_swap_ebits']} core+extra={row['core_plus_extra_pre']}/{row['core_plus_extra_post']} "
                            f"status={row['extract_status']} t={row['duration']}s+{row['duration_fixing']}s",
                            flush=True,
                        )
                    if done_cnt % 5 == 0 or done_cnt == total_jobs:
                        _write_core_csv_rows(out_path, _sort_core_rows(rows))
                pool.shutdown(wait=True)
            except Exception:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    for suite, m, qpu_size, n, method, seed in duplicate_suites:
        key = (suite, m, n, method, seed)
        if key not in done_keys:
            alias = dict(phys_cache[(m, n, method, seed)])
            alias["suite"] = suite
            rows.append(alias)
            done_keys.add(key)

    rows = _sort_core_rows(rows)
    _write_core_csv_rows(out_path, rows)
    print(f"[Core Baselines] Saved {len(rows)} rows to {out_path}", flush=True)
    return load_matched_core_baselines(out_path)


def _run_single_worker_job(job_json: str) -> None:
    """Execute one or more methods for a single (exp, suite, m, n, variant, seed) in isolation."""
    job = json.loads(job_json)
    exp_name = job["exp"]
    suite = job["suite"]
    m = int(job["m"])
    qpu_size = int(job["qpu_size"])
    n = int(job["n"])
    variant = job["variant"]
    methods = job["methods"]
    seed = int(job["seed"])
    extract_timeout = job.get("extract_timeout")

    baselines: dict[tuple, dict[str, Any]] = dict(load_core_baselines(REPO_ROOT))
    baselines.update(load_matched_core_baselines())
    qc_disqco, tk_pytket, stats = build_transpiled_pair(n, variant, seed=seed)
    qpu_sizes = [qpu_size] * m
    rows = []
    for method in methods:
        res = run_partitioner(
            method,
            qc_disqco,
            tk_pytket,
            qpu_sizes,
            seed=seed,
            extract_timeout=extract_timeout,
        )
        rows.append(
            _make_row(
                exp_name, suite, m, qpu_size, n, variant, stats, method, seed, res, baselines
            )
        )
    print("__WORKER_ROWS_START__")
    print(json.dumps(rows))


def _dispatch_worker_subprocess(job: dict[str, Any]) -> list[dict[str, Any]]:
    seed = int(job["seed"])
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    env["XDG_CONFIG_HOME"] = "/tmp"
    env.setdefault("MPLCONFIGDIR", "/tmp")
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "partitioner_experiments.noncore_exploration.run_experiments",
                "--worker-job",
                json.dumps(job),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Worker failed for job {job}: returncode={exc.returncode}\n"
            f"STDOUT:\n{exc.stdout}\nSTDERR:\n{exc.stderr}"
        ) from exc
    marker = "__WORKER_ROWS_START__\n"
    idx = proc.stdout.index(marker) + len(marker)
    return json.loads(proc.stdout[idx:].strip())


def run_exp0(seed: int) -> dict[str, Any]:
    print("[Exp 0] Running transpiler integrity & pitfall audit...")
    audit = run_pitfall_audit(
        qubit_counts=[8, 16, 24, 32, 40, 48],
        unitary_check_counts=[4, 6, 8],
        seed=seed,
    )
    out_path = AUDITS_RESULTS_DIR / "exp0_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"[Exp 0] Saved {out_path} (all_exact_passed={audit['all_exact_passed']})")
    return audit


def run_exp1(
    seed: int,
    baselines: dict[tuple[str, int, int, str], dict[str, Any]],
    resume: bool = False,
) -> list[dict[str, Any]]:
    print("[Exp 1] Running 4-variant transpiler & SWAP-orientation sweep (n=8..24, m=2,4)...")
    out_path = AUDITS_RESULTS_DIR / "exp1_variants.csv"
    rows: list[dict[str, Any]] = _load_existing_csv(out_path) if resume else []
    done_keys = {
        (r["suite"], int(r["num_partitions"]), int(r["num_qubits"]), r["variant"], r["method"], int(r["seed"]))
        for r in rows
    }

    for m in (2, 4):
        for n in (8, 16, 24):
            qpu_size = n // m
            qpu_sizes = [qpu_size] * m
            for variant in VARIANTS:
                qc_disqco, tk_pytket, stats = build_transpiled_pair(n, variant, seed=seed)
                for method in METHODS:
                    key = ("few_qpus", m, n, variant, method, seed)
                    if key in done_keys:
                        continue
                    res = run_partitioner(
                        method, qc_disqco, tk_pytket, qpu_sizes, seed=seed, extract_timeout=None
                    )
                    row = _make_row(
                        "exp1", "few_qpus", m, qpu_size, n, variant, stats, method, seed, res, baselines
                    )
                    rows.append(row)
                    done_keys.add(key)
                    _write_csv_rows(out_path, rows)
                    print(
                        f"  [Exp1] m={m} n={n} {variant:20s} {method:12s} "
                        f"pre={row['cost_pre']} (core+n/2={row['core_plus_half_n_pre']}, Δ={row['delta_pre']}) "
                        f"post={row['cost_post']} (core+n/2={row['core_plus_half_n_post']}, Δ={row['delta_post']})"
                    )
    _write_csv_rows(out_path, rows)
    print(f"[Exp 1] Saved {len(rows)} rows to {out_path}")
    return rows


def _select_exp2_variants(exp1_rows: list[dict[str, Any]]) -> tuple[str, ...]:
    """Select canonical variants; default to (fwd, rev, pytket) if Exp 1 cache is absent."""
    if not exp1_rows:
        ordered = ("qiskit_opt1_fwd", "qiskit_opt1_rev", "pytket_dqc_exact")
        print(f"[Exp 2] No Exp 1 cache found; defaulting variants to: {ordered}")
        return ordered

    by_cfg: dict[tuple[int, int, str], dict[str, tuple[int, int]]] = {}
    for r in exp1_rows:
        m = int(r["num_partitions"])
        n = int(r["num_qubits"])
        method = r["method"]
        v = r["variant"]
        pre = int(r["cost_pre"])
        post = int(r["cost_post"]) if r["cost_post"] != "" else 10**9
        by_cfg.setdefault((m, n, method), {})[v] = (pre, post)

    selected = ["qiskit_opt1_fwd", "pytket_dqc_exact"]
    for cand in ("qiskit_opt1_rev", "qiskit_opt3_no_elide"):
        strictly_better = False
        for cfg_map in by_cfg.values():
            if "qiskit_opt1_fwd" in cfg_map and cand in cfg_map:
                fwd_pre, fwd_post = cfg_map["qiskit_opt1_fwd"]
                c_pre, c_post = cfg_map[cand]
                if c_pre < fwd_pre or c_post < fwd_post:
                    strictly_better = True
                    break
        if strictly_better:
            selected.append(cand)
    ordered = tuple(v for v in ("qiskit_opt1_fwd", "qiskit_opt1_rev", "qiskit_opt3_no_elide", "pytket_dqc_exact") if v in selected)
    print(f"[Exp 2] Selected variants: {ordered}")
    return ordered


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    v_order = {v: i for i, v in enumerate(VARIANTS)}
    m_order = {m: i for i, m in enumerate(METHODS)}
    return sorted(
        rows,
        key=lambda r: (
            str(r.get("exp", "")),
            0 if r["suite"] == "few_qpus" else 1,
            int(r["num_partitions"]),
            int(r["num_qubits"]),
            v_order.get(r["variant"], 99),
            m_order.get(r["method"], 99),
            int(r["seed"]),
        ),
    )


def _write_summary_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def aggregate_exp2_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate multi-seed Exp 2 rows into mean/std/min/max per (suite, m, n, variant, method)."""
    grouped: dict[tuple[str, int, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (
            r["suite"],
            int(r["num_partitions"]),
            int(r["num_qubits"]),
            r["variant"],
            r["method"],
        )
        grouped[key].append(r)

    v_order = {v: i for i, v in enumerate(VARIANTS)}
    m_order = {m: i for i, m in enumerate(METHODS)}
    sorted_keys = sorted(
        grouped.keys(),
        key=lambda k: (
            0 if k[0] == "few_qpus" else 1,
            k[1],
            k[2],
            v_order.get(k[3], 99),
            m_order.get(k[4], 99),
        ),
    )

    summary_rows: list[dict[str, Any]] = []
    for key in sorted_keys:
        g = sorted(grouped[key], key=lambda r: int(r["seed"]))
        ref = g[0]
        half_n = int(ref["num_qubits"]) // 2
        pre_vals = [int(r["cost_pre"]) for r in g if str(r.get("cost_pre", "")) != ""]
        post_vals = [int(r["cost_post"]) for r in g if str(r.get("cost_post", "")) != ""]
        core_pre_vals = [int(r["core_pre"]) for r in g if str(r.get("core_pre", "")) != ""]
        core_post_vals = [int(r["core_post"]) for r in g if str(r.get("core_post", "")) != ""]
        core_extra_vals = [
            int(r["core_extra_swap_ebits"])
            for r in g
            if str(r.get("core_extra_swap_ebits", "")) != ""
        ]
        cpe_pre_vals = [
            int(r["core_plus_extra_pre"])
            for r in g
            if str(r.get("core_plus_extra_pre", "")) != ""
        ]
        cpe_post_vals = [
            int(r["core_plus_extra_post"])
            for r in g
            if str(r.get("core_plus_extra_post", "")) != ""
        ]

        pre_mean = round(statistics.mean(pre_vals), 4) if pre_vals else None
        pre_std = round(statistics.pstdev(pre_vals), 4) if len(pre_vals) > 1 else (0.0 if pre_vals else None)
        pre_min = min(pre_vals) if pre_vals else None
        pre_max = max(pre_vals) if pre_vals else None

        post_mean = round(statistics.mean(post_vals), 4) if post_vals else None
        post_std = round(statistics.pstdev(post_vals), 4) if len(post_vals) > 1 else (0.0 if post_vals else None)
        post_min = min(post_vals) if post_vals else None
        post_max = max(post_vals) if post_vals else None

        core_pre_mean = round(statistics.mean(core_pre_vals), 4) if core_pre_vals else None
        core_pre_std = round(statistics.pstdev(core_pre_vals), 4) if len(core_pre_vals) > 1 else (0.0 if core_pre_vals else None)
        core_pre_min = min(core_pre_vals) if core_pre_vals else None
        core_pre_max = max(core_pre_vals) if core_pre_vals else None

        core_post_mean = round(statistics.mean(core_post_vals), 4) if core_post_vals else None
        core_post_std = round(statistics.pstdev(core_post_vals), 4) if len(core_post_vals) > 1 else (0.0 if core_post_vals else None)
        core_post_min = min(core_post_vals) if core_post_vals else None
        core_post_max = max(core_post_vals) if core_post_vals else None

        core_extra_mean = round(statistics.mean(core_extra_vals), 4) if core_extra_vals else None
        core_extra_min = min(core_extra_vals) if core_extra_vals else None
        core_extra_max = max(core_extra_vals) if core_extra_vals else None

        cpe_pre_mean = round(statistics.mean(cpe_pre_vals), 4) if cpe_pre_vals else None
        cpe_pre_std = round(statistics.pstdev(cpe_pre_vals), 4) if len(cpe_pre_vals) > 1 else (0.0 if cpe_pre_vals else None)
        cpe_pre_min = min(cpe_pre_vals) if cpe_pre_vals else None
        cpe_pre_max = max(cpe_pre_vals) if cpe_pre_vals else None

        cpe_post_mean = round(statistics.mean(cpe_post_vals), 4) if cpe_post_vals else None
        cpe_post_std = round(statistics.pstdev(cpe_post_vals), 4) if len(cpe_post_vals) > 1 else (0.0 if cpe_post_vals else None)
        cpe_post_min = min(cpe_post_vals) if cpe_post_vals else None
        cpe_post_max = max(cpe_post_vals) if cpe_post_vals else None

        cp_pre_mean = round(core_pre_mean + half_n, 4) if core_pre_mean is not None else None
        cp_pre_min = (core_pre_min + half_n) if core_pre_min is not None else None
        cp_post_mean = round(core_post_mean + half_n, 4) if core_post_mean is not None else None
        cp_post_min = (core_post_min + half_n) if core_post_min is not None else None

        dpre_mean = round(pre_mean - cpe_pre_mean, 4) if (pre_mean is not None and cpe_pre_mean is not None) else None
        dpre_min = (pre_min - cpe_pre_min) if (pre_min is not None and cpe_pre_min is not None) else None
        dpost_mean = round(post_mean - cpe_post_mean, 4) if (post_mean is not None and cpe_post_mean is not None) else None
        dpost_min = (post_min - cpe_post_min) if (post_min is not None and cpe_post_min is not None) else None

        dpre_half_n_mean = round(pre_mean - cp_pre_mean, 4) if (pre_mean is not None and cp_pre_mean is not None) else None
        dpre_half_n_min = (pre_min - cp_pre_min) if (pre_min is not None and cp_pre_min is not None) else None
        dpost_half_n_mean = round(post_mean - cp_post_mean, 4) if (post_mean is not None and cp_post_mean is not None) else None
        dpost_half_n_min = (post_min - cp_post_min) if (post_min is not None and cp_post_min is not None) else None

        coloc_vals = [
            float(r["swap_colocation_frac"])
            for r in g
            if str(r.get("cost_pre", "")) != "" and str(r.get("colocated_swap_pairs", "")) != ""
        ]
        merged_vals = [
            int(r["merged_qft_swap_hyperedges"])
            for r in g
            if str(r.get("cost_pre", "")) != ""
        ]
        dur_vals = [float(r["duration"]) for r in g if str(r.get("duration", "")) != ""]
        fix_vals = [float(r["duration_fixing"]) for r in g if str(r.get("duration_fixing", "")) != ""]

        status_counts: dict[str, int] = defaultdict(int)
        for r in g:
            st = str(r.get("extract_status", "ok"))
            if st != "ok":
                status_counts[st] += 1
        non_ok_str = ";".join(f"{k}:{v}" for k, v in sorted(status_counts.items()))

        summary_rows.append(
            {
                "suite": ref["suite"],
                "num_partitions": int(ref["num_partitions"]),
                "qpu_size": int(ref["qpu_size"]),
                "num_qubits": int(ref["num_qubits"]),
                "variant": ref["variant"],
                "source_transpiler": ref["source_transpiler"],
                "method": ref["method"],
                "framework": ref["framework"],
                "num_runs": len(g),
                "valid_pre_runs": len(pre_vals),
                "valid_post_runs": len(post_vals),
                "valid_core_pre_runs": len(core_pre_vals),
                "valid_core_post_runs": len(core_post_vals),
                "seeds": ",".join(str(r["seed"]) for r in g),
                "cost_pre_mean": "" if pre_mean is None else pre_mean,
                "cost_pre_std": "" if pre_std is None else pre_std,
                "cost_pre_min": "" if pre_min is None else pre_min,
                "cost_pre_max": "" if pre_max is None else pre_max,
                "cost_post_mean": "" if post_mean is None else post_mean,
                "cost_post_std": "" if post_std is None else post_std,
                "cost_post_min": "" if post_min is None else post_min,
                "cost_post_max": "" if post_max is None else post_max,
                "core_pre": "" if core_pre_mean is None else core_pre_mean,
                "core_pre_mean": "" if core_pre_mean is None else core_pre_mean,
                "core_pre_std": "" if core_pre_std is None else core_pre_std,
                "core_pre_min": "" if core_pre_min is None else core_pre_min,
                "core_pre_max": "" if core_pre_max is None else core_pre_max,
                "core_post": "" if core_post_mean is None else core_post_mean,
                "core_post_mean": "" if core_post_mean is None else core_post_mean,
                "core_post_std": "" if core_post_std is None else core_post_std,
                "core_post_min": "" if core_post_min is None else core_post_min,
                "core_post_max": "" if core_post_max is None else core_post_max,
                "core_extra_swap_ebits_mean": "" if core_extra_mean is None else core_extra_mean,
                "core_extra_swap_ebits_min": "" if core_extra_min is None else core_extra_min,
                "core_extra_swap_ebits_max": "" if core_extra_max is None else core_extra_max,
                "core_plus_extra_pre": "" if cpe_pre_mean is None else cpe_pre_mean,
                "core_plus_extra_pre_mean": "" if cpe_pre_mean is None else cpe_pre_mean,
                "core_plus_extra_pre_std": "" if cpe_pre_std is None else cpe_pre_std,
                "core_plus_extra_pre_min": "" if cpe_pre_min is None else cpe_pre_min,
                "core_plus_extra_pre_max": "" if cpe_pre_max is None else cpe_pre_max,
                "core_plus_extra_post": "" if cpe_post_mean is None else cpe_post_mean,
                "core_plus_extra_post_mean": "" if cpe_post_mean is None else cpe_post_mean,
                "core_plus_extra_post_std": "" if cpe_post_std is None else cpe_post_std,
                "core_plus_extra_post_min": "" if cpe_post_min is None else cpe_post_min,
                "core_plus_extra_post_max": "" if cpe_post_max is None else cpe_post_max,
                "core_plus_half_n_pre": "" if cp_pre_mean is None else cp_pre_mean,
                "core_plus_half_n_pre_mean": "" if cp_pre_mean is None else cp_pre_mean,
                "core_plus_half_n_pre_min": "" if cp_pre_min is None else cp_pre_min,
                "core_plus_half_n_post": "" if cp_post_mean is None else cp_post_mean,
                "core_plus_half_n_post_mean": "" if cp_post_mean is None else cp_post_mean,
                "core_plus_half_n_post_min": "" if cp_post_min is None else cp_post_min,
                "delta_pre_mean": "" if dpre_mean is None else dpre_mean,
                "delta_pre_min": "" if dpre_min is None else dpre_min,
                "delta_post_mean": "" if dpost_mean is None else dpost_mean,
                "delta_post_min": "" if dpost_min is None else dpost_min,
                "beats_core_pre_mean": "" if dpre_mean is None else (dpre_mean < 0),
                "beats_core_pre_min": "" if dpre_min is None else (dpre_min < 0),
                "beats_core_post_mean": "" if dpost_mean is None else (dpost_mean < 0),
                "beats_core_post_min": "" if dpost_min is None else (dpost_min < 0),
                "wins_pre_count": sum(1 for r in g if str(r.get("beats_core_pre")) == "True"),
                "wins_post_count": sum(1 for r in g if str(r.get("beats_core_post")) == "True"),
                "delta_half_n_pre_mean": "" if dpre_half_n_mean is None else dpre_half_n_mean,
                "delta_half_n_pre_min": "" if dpre_half_n_min is None else dpre_half_n_min,
                "delta_half_n_post_mean": "" if dpost_half_n_mean is None else dpost_half_n_mean,
                "delta_half_n_post_min": "" if dpost_half_n_min is None else dpost_half_n_min,
                "beats_core_half_n_pre_mean": "" if dpre_half_n_mean is None else (dpre_half_n_mean < 0),
                "beats_core_half_n_pre_min": "" if dpre_half_n_min is None else (dpre_half_n_min < 0),
                "beats_core_half_n_post_mean": "" if dpost_half_n_mean is None else (dpost_half_n_mean < 0),
                "beats_core_half_n_post_min": "" if dpost_half_n_min is None else (dpost_half_n_min < 0),
                "wins_half_n_pre_count": sum(1 for r in g if str(r.get("beats_core_half_n_pre")) == "True"),
                "wins_half_n_post_count": sum(1 for r in g if str(r.get("beats_core_half_n_post")) == "True"),
                "analytical_gate_packed_noncore": ref["analytical_gate_packed_noncore"],
                "analytical_detached_gate_noncore": ref["analytical_detached_gate_noncore"],
                "analytical_two_phase_lb": ref["analytical_two_phase_lb"],
                "analytical_two_phase_ub": ref["analytical_two_phase_ub"],
                "analytical_linear_topology": ref["analytical_linear_topology"],
                "swap_colocation_frac_mean": round(statistics.mean(coloc_vals), 6) if coloc_vals else 0.0,
                "swap_colocation_frac_min": round(min(coloc_vals), 6) if coloc_vals else 0.0,
                "swap_colocation_frac_max": round(max(coloc_vals), 6) if coloc_vals else 0.0,
                "merged_qft_swap_hyperedges_mean": round(statistics.mean(merged_vals), 4) if merged_vals else 0.0,
                "duration_mean": round(statistics.mean(dur_vals), 6) if dur_vals else 0.0,
                "duration_fixing_mean": round(statistics.mean(fix_vals), 6) if fix_vals else 0.0,
                "non_ok_statuses": non_ok_str,
            }
        )
    return summary_rows


def run_exp2(
    seeds: list[int],
    baselines: dict[tuple, dict[str, Any]],
    exp1_rows: list[dict[str, Any]],
    extract_timeout: float,
    workers: int = 4,
    resume: bool = False,
) -> list[dict[str, Any]]:
    print(
        f"[Exp 2] Running full cross-transpiler scaling benchmark "
        f"(n=8..48, seeds={seeds}, workers={workers})..."
    )
    matched_core = run_core_baselines(
        seeds,
        extract_timeout=extract_timeout,
        workers=workers,
        resume=resume,
    )
    baselines = dict(baselines)
    baselines.update(matched_core)

    out_path = RESULTS_DIR / "exp2_scaling.csv"
    summary_path = RESULTS_DIR / "exp2_scaling_summary.csv"
    variants = _select_exp2_variants(exp1_rows)
    exp1_cache = {
        (r["suite"], int(r["num_partitions"]), int(r["num_qubits"]), r["variant"], r["method"], int(r["seed"])): r
        for r in exp1_rows
    }

    rows: list[dict[str, Any]] = _load_existing_csv(out_path) if resume else []
    seed_set = set(seeds)
    # Keep only rows belonging to the requested seed set when resuming
    rows = [r for r in rows if int(r["seed"]) in seed_set]
    done_keys = {
        (r["suite"], int(r["num_partitions"]), int(r["num_qubits"]), r["variant"], r["method"], int(r["seed"]))
        for r in rows
    }
    # Index computed rows by physical circuit/partitioner key (m, n, variant, method, seed)
    # so identical configs (e.g. m=2,n=16 and m=4,n=32) and cached Exp1/Exp4 runs are reused.
    phys_cache: dict[tuple[int, int, str, str, int], dict[str, Any]] = {}
    exp4_path = AUDITS_RESULTS_DIR / "exp4_reproducibility.csv"
    if exp4_path.exists():
        for r in _load_existing_csv(exp4_path):
            if str(r.get("exp", "")).startswith("exp4_seed_") and int(r["seed"]) in seed_set:
                phys_cache[
                    (int(r["num_partitions"]), int(r["num_qubits"]), r["variant"], r["method"], int(r["seed"]))
                ] = r
    for r in exp1_rows:
        if int(r["seed"]) in seed_set:
            phys_cache[(int(r["num_partitions"]), int(r["num_qubits"]), r["variant"], r["method"], int(r["seed"]))] = r
    for r in rows:
        phys_cache[(int(r["num_partitions"]), int(r["num_qubits"]), r["variant"], r["method"], int(r["seed"]))] = r

    configs: list[tuple[str, int, int, int]] = []
    for m in (2, 4):
        for n in (8, 16, 24, 32, 40, 48):
            configs.append(("few_qpus", m, n // m, n))
    for m in (2, 3, 4, 5, 6):
        configs.append(("many_qpus", m, 8, m * 8))

    # First attach cached Exp1/Exp4/existing physical rows; collect remaining unique physical jobs
    pending_jobs: list[dict[str, Any]] = []
    duplicate_suites: list[tuple[str, int, int, int, str, str, int]] = []
    seen_phys_jobs: set[tuple[int, int, str, str, int]] = set()

    for seed in seeds:
        for suite, m, qpu_size, n in configs:
            timeout_for_n = extract_timeout if n >= 32 else None
            for variant in variants:
                for method in METHODS:
                    key = (suite, m, n, variant, method, seed)
                    if key in done_keys:
                        continue
                    if key in exp1_cache:
                        cached = dict(exp1_cache[key])
                        cached["exp"] = "exp2"
                        rows.append(cached)
                        done_keys.add(key)
                        continue
                    phys_key = (m, n, variant, method, seed)
                    if phys_key in phys_cache:
                        rows.append(_reattach_suite_baseline(phys_cache[phys_key], "exp2", suite, baselines))
                        done_keys.add(key)
                        continue
                    if phys_key in seen_phys_jobs:
                        duplicate_suites.append((suite, m, qpu_size, n, variant, method, seed))
                        continue
                    seen_phys_jobs.add(phys_key)
                    pending_jobs.append(
                        {
                            "exp": "exp2",
                            "suite": suite,
                            "m": m,
                            "qpu_size": qpu_size,
                            "n": n,
                            "variant": variant,
                            "methods": [method],
                            "seed": seed,
                            "extract_timeout": timeout_for_n,
                        }
                    )

    # Longest-Processing-Time-first ordering to minimize tail stragglers across parallel workers
    method_weight = {
        "GCP-S": 7,
        "GCP-E": 6,
        "PYTKET_PHE": 5,
        "PYTKET_PE": 4,
        "PYTKET_AESD": 3,
        "MLFM_R": 2,
        "FGP-rOEE": 1,
    }
    pending_jobs.sort(
        key=lambda j: (j["n"], method_weight.get(j["methods"][0], 0), j["m"]),
        reverse=True,
    )

    rows = _sort_rows(rows)
    _write_csv_rows(out_path, rows)
    print(
        f"  [Exp2] Reused {len(rows)} cached rows; {len(pending_jobs)} worker jobs to run "
        f"({len(duplicate_suites)} cross-suite aliases).",
        flush=True,
    )

    total_jobs = len(pending_jobs)
    t_start = time.time()
    if pending_jobs:
        if workers <= 1:
            for done_cnt, job in enumerate(pending_jobs, start=1):
                new_rows = _dispatch_worker_subprocess(job)
                for row in new_rows:
                    rows.append(row)
                    phys_cache[(int(row["num_partitions"]), int(row["num_qubits"]), row["variant"], row["method"], int(row["seed"]))] = row
                    print(
                        f"  [Exp2 {done_cnt}/{total_jobs}] seed={row['seed']} {row['suite']} "
                        f"m={row['num_partitions']} n={row['num_qubits']} {row['variant']:18s} "
                        f"{row['method']:12s} pre={row['cost_pre']} (Δ={row['delta_pre']}) "
                        f"post={row['cost_post']} (Δ={row['delta_post']}) status={row['extract_status']} "
                        f"t={row['duration']}s+{row['duration_fixing']}s",
                        flush=True,
                    )
                _write_csv_rows(out_path, _sort_rows(rows))
        else:
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                future_to_job = {
                    pool.submit(_dispatch_worker_subprocess, job): job
                    for job in pending_jobs
                }
                done_cnt = 0
                for fut in as_completed(future_to_job):
                    done_cnt += 1
                    new_rows = fut.result()
                    for row in new_rows:
                        rows.append(row)
                        phys_cache[(int(row["num_partitions"]), int(row["num_qubits"]), row["variant"], row["method"], int(row["seed"]))] = row
                        elapsed = time.time() - t_start
                        print(
                            f"  [Exp2 {done_cnt}/{total_jobs} | {elapsed/60:.1f}m] seed={row['seed']} "
                            f"{row['suite']} m={row['num_partitions']} n={row['num_qubits']} "
                            f"{row['variant']:18s} {row['method']:12s} pre={row['cost_pre']} (Δ={row['delta_pre']}) "
                            f"post={row['cost_post']} (Δ={row['delta_post']}) status={row['extract_status']} "
                            f"t={row['duration']}s+{row['duration_fixing']}s",
                            flush=True,
                        )
                    if done_cnt % 5 == 0 or done_cnt == total_jobs:
                        _write_csv_rows(out_path, _sort_rows(rows))
                pool.shutdown(wait=True)
            except Exception:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    # Materialize cross-suite aliases (e.g. many_qpus m=2,n=16 and m=4,n=32)
    for suite, m, qpu_size, n, variant, method, seed in duplicate_suites:
        key = (suite, m, n, variant, method, seed)
        if key not in done_keys:
            phys_row = phys_cache[(m, n, variant, method, seed)]
            rows.append(_reattach_suite_baseline(phys_row, "exp2", suite, baselines))
            done_keys.add(key)

    # Re-attach matched per-seed core baselines to all rows (including resumed/cached rows)
    rows = [_reattach_suite_baseline(r, "exp2", r["suite"], baselines) for r in rows]
    rows = _sort_rows(rows)
    _write_csv_rows(out_path, rows)
    summary_rows = aggregate_exp2_summary(rows)
    _write_summary_csv_rows(summary_path, summary_rows)
    print(f"[Exp 2] Saved {len(rows)} rows to {out_path} and {len(summary_rows)} summary rows to {summary_path}")
    return rows


def run_exp3(
    exp1_rows: list[dict[str, Any]], exp2_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    print("[Exp 3] Analyzing mechanism & placement across all runs (per-run, mean, and min)...")
    all_rows = exp2_rows if exp2_rows else exp1_rows
    summary_rows = aggregate_exp2_summary(all_rows)
    if exp2_rows:
        _write_summary_csv_rows(RESULTS_DIR / "exp2_scaling_summary.csv", summary_rows)

    seeds_used = sorted({int(r["seed"]) for r in all_rows})
    wins_pre = [r for r in all_rows if str(r.get("beats_core_pre")) == "True"]
    wins_post = [r for r in all_rows if str(r.get("beats_core_post")) == "True"]

    def _summarize(subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in subset:
            out.append(
                {
                    "suite": r["suite"],
                    "m": int(r["num_partitions"]),
                    "n": int(r["num_qubits"]),
                    "variant": r["variant"],
                    "method": r["method"],
                    "seed": int(r["seed"]),
                    "cost_pre": int(r["cost_pre"]),
                    "core_extra_swap_ebits": int(r["core_extra_swap_ebits"])
                    if str(r.get("core_extra_swap_ebits", "")) != ""
                    else None,
                    "core_plus_extra_pre": int(r["core_plus_extra_pre"])
                    if str(r.get("core_plus_extra_pre", "")) != ""
                    else None,
                    "core_plus_half_n_pre": int(r["core_plus_half_n_pre"])
                    if str(r.get("core_plus_half_n_pre", "")) != ""
                    else None,
                    "delta_pre": int(r["delta_pre"]),
                    "cost_post": int(r["cost_post"]) if r["cost_post"] != "" else None,
                    "core_plus_extra_post": int(r["core_plus_extra_post"])
                    if str(r.get("core_plus_extra_post", "")) != ""
                    else None,
                    "core_plus_half_n_post": int(r["core_plus_half_n_post"])
                    if str(r.get("core_plus_half_n_post", "")) != ""
                    else None,
                    "delta_post": int(r["delta_post"]) if r["delta_post"] != "" else None,
                    "analytical_gate_packed_noncore": int(r["analytical_gate_packed_noncore"]),
                    "analytical_detached_gate_noncore": int(r["analytical_detached_gate_noncore"]),
                    "analytical_two_phase_lb": int(r["analytical_two_phase_lb"]),
                    "colocated_swap_pairs": int(r["colocated_swap_pairs"]),
                    "total_swap_pairs": int(r["total_swap_pairs"]),
                    "swap_colocation_frac": float(r["swap_colocation_frac"]),
                    "merged_qft_swap_hyperedges": int(r["merged_qft_swap_hyperedges"]),
                }
            )
        return out

    by_method: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_method.setdefault(r["method"], []).append(r)

    method_summary = {}
    for method, mrows in by_method.items():
        valid_rows = [r for r in mrows if r.get("cost_pre", "") != ""]
        valid_post_rows = [r for r in mrows if r.get("cost_post", "") != ""]
        coloc_fracs = [
            float(r["swap_colocation_frac"])
            for r in valid_rows
            if r.get("colocated_swap_pairs", "") != ""
        ]
        merged = [int(r["merged_qft_swap_hyperedges"]) for r in valid_rows]
        pre_wins = sum(1 for r in valid_rows if str(r.get("beats_core_pre")) == "True")
        post_wins = sum(1 for r in valid_post_rows if str(r.get("beats_core_post")) == "True")
        method_summary[method] = {
            "total_runs": len(mrows),
            "valid_pre_runs": len(valid_rows),
            "valid_post_runs": len(valid_post_rows),
            "wins_pre": pre_wins,
            "wins_post": post_wins,
            "mean_swap_colocation_frac": round(sum(coloc_fracs) / len(coloc_fracs), 4)
            if coloc_fracs
            else 0.0,
            "max_swap_colocation_frac": round(max(coloc_fracs), 4) if coloc_fracs else 0.0,
            "mean_merged_qft_swap_hyperedges": round(sum(merged) / len(merged), 2)
            if merged
            else 0.0,
        }

    def _build_agg_block(stat: str) -> dict[str, Any]:
        cpre_k = f"cost_pre_{stat}"
        cpost_k = f"cost_post_{stat}"
        bpre_k = f"beats_core_pre_{stat}"
        bpost_k = f"beats_core_post_{stat}"
        bpre_hn_k = f"beats_core_half_n_pre_{stat}"
        bpost_hn_k = f"beats_core_half_n_post_{stat}"
        by_m_agg: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sr in summary_rows:
            by_m_agg[sr["method"]].append(sr)
        m_sum = {}
        for method, srows in by_m_agg.items():
            v_pre = [sr for sr in srows if str(sr.get(cpre_k, "")) != ""]
            v_post = [sr for sr in srows if str(sr.get(cpost_k, "")) != ""]
            m_sum[method] = {
                "total_configs": len(srows),
                "valid_pre_configs": len(v_pre),
                "valid_post_configs": len(v_post),
                "wins_pre": sum(1 for sr in v_pre if str(sr.get(bpre_k)) == "True"),
                "wins_post": sum(1 for sr in v_post if str(sr.get(bpost_k)) == "True"),
                "wins_half_n_pre": sum(1 for sr in v_pre if str(sr.get(bpre_hn_k)) == "True"),
                "wins_half_n_post": sum(1 for sr in v_post if str(sr.get(bpost_hn_k)) == "True"),
                "mean_swap_colocation_frac": round(
                    sum(float(sr["swap_colocation_frac_mean"]) for sr in v_pre) / len(v_pre), 4
                )
                if v_pre
                else 0.0,
                "mean_merged_qft_swap_hyperedges": round(
                    sum(float(sr["merged_qft_swap_hyperedges_mean"]) for sr in v_pre) / len(v_pre), 2
                )
                if v_pre
                else 0.0,
            }

        beats_ana_agg = []
        for sr in summary_rows:
            if str(sr.get(cpre_k, "")) == "":
                continue
            best_ana = min(
                int(sr["analytical_gate_packed_noncore"]),
                int(sr["analytical_detached_gate_noncore"]),
                int(sr["analytical_two_phase_lb"]),
                int(sr["analytical_linear_topology"]),
            )
            c_pre = float(sr[cpre_k])
            c_post = float(sr[cpost_k]) if str(sr.get(cpost_k, "")) != "" else None
            if c_pre < best_ana or (c_post is not None and c_post < best_ana):
                beats_ana_agg.append(
                    {
                        "suite": sr["suite"],
                        "m": int(sr["num_partitions"]),
                        "n": int(sr["num_qubits"]),
                        "variant": sr["variant"],
                        "method": sr["method"],
                        "cost_pre": int(c_pre) if stat == "min" else round(c_pre, 2),
                        "cost_post": (
                            (int(c_post) if stat == "min" else round(c_post, 2))
                            if c_post is not None
                            else None
                        ),
                        "best_analytical": best_ana,
                    }
                )
        return {
            "total_configs": len(summary_rows),
            "num_wins_pre": sum(1 for sr in summary_rows if str(sr.get(bpre_k)) == "True"),
            "num_wins_post": sum(1 for sr in summary_rows if str(sr.get(bpost_k)) == "True"),
            "num_wins_half_n_pre": sum(1 for sr in summary_rows if str(sr.get(bpre_hn_k)) == "True"),
            "num_wins_half_n_post": sum(1 for sr in summary_rows if str(sr.get(bpost_hn_k)) == "True"),
            "num_beats_all_analytical": len(beats_ana_agg),
            "num_beats_all_analytical_post": sum(
                1 for b in beats_ana_agg if b["cost_post"] is not None and b["cost_post"] < b["best_analytical"]
            ),
            "beats_all_analytical": beats_ana_agg,
            "method_summary": m_sum,
        }

    beats_all_analytical = []
    partitioner_errors = []
    for r in all_rows:
        if r.get("cost_pre", "") == "":
            partitioner_errors.append(
                {
                    "suite": r["suite"],
                    "m": int(r["num_partitions"]),
                    "n": int(r["num_qubits"]),
                    "variant": r["variant"],
                    "method": r["method"],
                    "seed": int(r["seed"]),
                    "extract_status": r.get("extract_status", "partitioner_error"),
                }
            )
            continue
        best_ana = min(
            int(r["analytical_gate_packed_noncore"]),
            int(r["analytical_detached_gate_noncore"]),
            int(r["analytical_two_phase_lb"]),
            int(r["analytical_linear_topology"]),
        )
        c_pre = int(r["cost_pre"])
        c_post = int(r["cost_post"]) if r["cost_post"] != "" else None
        if c_pre < best_ana or (c_post is not None and c_post < best_ana):
            beats_all_analytical.append(
                {
                    "suite": r["suite"],
                    "m": int(r["num_partitions"]),
                    "n": int(r["num_qubits"]),
                    "variant": r["variant"],
                    "method": r["method"],
                    "seed": int(r["seed"]),
                    "cost_pre": c_pre,
                    "cost_post": c_post,
                    "best_analytical": best_ana,
                }
            )

    core_rows = _load_existing_csv(RESULTS_DIR / "exp2_core_baselines.csv")
    core_by_method: dict[str, list[dict[str, str]]] = defaultdict(list)
    for cr in core_rows:
        if int(cr["seed"]) in set(seeds_used):
            core_by_method[cr["method"]].append(cr)
    core_method_summary = {}
    for method in METHODS:
        crows = [r for r in core_by_method.get(method, []) if r.get("extra_swap_ebits", "") != ""]
        if not crows:
            continue
        extras = [int(r["extra_swap_ebits"]) for r in crows]
        cross_fracs = [
            int(r["cross_qpu_swap_pairs"]) / (int(r["num_qubits"]) // 2) for r in crows
        ]
        coloc_fracs_c = [
            int(r["colocated_swap_pairs_final"]) / (int(r["num_qubits"]) // 2) for r in crows
        ]
        extra_over_n = [int(r["extra_swap_ebits"]) / int(r["num_qubits"]) for r in crows]
        core_method_summary[method] = {
            "total_core_runs": len(crows),
            "mean_extra_swap_ebits": round(statistics.mean(extras), 2),
            "min_extra_swap_ebits": min(extras),
            "max_extra_swap_ebits": max(extras),
            "mean_cross_qpu_swap_frac": round(statistics.mean(cross_fracs), 4),
            "mean_core_final_colocation_frac": round(statistics.mean(coloc_fracs_c), 4),
            "mean_extra_over_n": round(statistics.mean(extra_over_n), 4),
        }

    mean_agg = _build_agg_block("mean")
    min_agg = _build_agg_block("min")
    summary = {
        "baseline_type": "core_plus_extra_swaps",
        "num_seeds": len(seeds_used),
        "seeds": seeds_used,
        "total_configs": len(summary_rows),
        "total_runs_analyzed": len(all_rows),
        "num_wins_pre": len(wins_pre),
        "num_wins_post": len(wins_post),
        "wins_pre": _summarize(wins_pre),
        "wins_post": _summarize(wins_post),
        "method_summary": method_summary,
        "core_method_summary": core_method_summary,
        "beats_all_analytical": beats_all_analytical,
        "partitioner_errors": partitioner_errors,
        "mean_aggregation": mean_agg,
        "min_aggregation": min_agg,
    }
    out_path = RESULTS_DIR / "exp3_mechanism.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[Exp 3] Saved {out_path} "
        f"(seeds={len(seeds_used)}, configs={len(summary_rows)}, "
        f"mean wins pre/post={mean_agg['num_wins_pre']}/{mean_agg['num_wins_post']}, "
        f"min wins pre/post={min_agg['num_wins_pre']}/{min_agg['num_wins_post']})"
    )
    return summary


def _run_repro_worker_subprocess(seed: int, configs: list[tuple[str, int, int]]) -> list[dict[str, Any]]:
    payload_cfg = json.dumps(configs)
    code = f"""
import json, logging
logging.getLogger().setLevel(logging.WARNING)
from pathlib import Path
from partitioner_experiments.noncore_exploration.circuits import build_transpiled_pair
from partitioner_experiments.noncore_exploration.partitioners import METHODS, load_core_baselines, run_partitioner
from partitioner_experiments.noncore_exploration.run_experiments import _make_row, load_matched_core_baselines

seed = {seed}
configs = json.loads({payload_cfg!r})
baselines = dict(load_core_baselines(Path.cwd()))
baselines.update(load_matched_core_baselines())
out = []
for suite, m, n in configs:
    qpu_size = n // m
    qpu_sizes = [qpu_size] * m
    for variant in ('qiskit_opt1_fwd', 'pytket_dqc_exact'):
        qc, tk, stats = build_transpiled_pair(n, variant, seed=seed)
        for method in METHODS:
            res = run_partitioner(method, qc, tk, qpu_sizes, seed=seed, extract_timeout=None)
            out.append(_make_row('exp4', suite, m, qpu_size, n, variant, stats, method, seed, res, baselines))
print('__REPRO_JSON_START__')
print(json.dumps(out))
"""
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    env["XDG_CONFIG_HOME"] = "/tmp"
    env.setdefault("MPLCONFIGDIR", "/tmp")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    marker = "__REPRO_JSON_START__\n"
    idx = proc.stdout.index(marker) + len(marker)
    return json.loads(proc.stdout[idx:].strip())


def run_exp4(seed: int, workers: int = 4) -> list[dict[str, Any]]:
    print(f"[Exp 4] Running determinism & multi-seed robustness verification (workers={workers})...")
    det_configs = [("few_qpus", 2, 8), ("few_qpus", 4, 8), ("few_qpus", 2, 16), ("few_qpus", 4, 16)]
    det_run1 = _run_repro_worker_subprocess(seed, det_configs)
    det_run2 = _run_repro_worker_subprocess(seed, det_configs)

    mismatches = 0
    for r1, r2 in zip(det_run1, det_run2):
        for field in (
            "cost_pre",
            "cost_post",
            "two_qubit_gates",
            "colocated_swap_pairs",
            "merged_qft_swap_hyperedges",
            "placement_final",
        ):
            if r1[field] != r2[field]:
                mismatches += 1
                print(
                    f"  [MISMATCH] {r1['suite']} m={r1['num_partitions']} n={r1['num_qubits']} "
                    f"{r1['variant']} {r1['method']} field={field}: {r1[field]} != {r2[field]}"
                )
    assert mismatches == 0, f"Determinism failed with {mismatches} mismatches!"
    print(f"  [Exp 4] Determinism verified across {len(det_run1)} configs (0 mismatches).")

    multi_seed_configs = [
        ("few_qpus", 2, 8),
        ("few_qpus", 4, 8),
        ("few_qpus", 2, 16),
        ("few_qpus", 4, 16),
        ("few_qpus", 2, 24),
        ("few_qpus", 4, 24),
        ("many_qpus", 3, 24),
    ]
    all_rows: list[dict[str, Any]] = []
    for r in det_run1:
        r["exp"] = "exp4_det_run1"
        all_rows.append(r)
    for r in det_run2:
        r["exp"] = "exp4_det_run2"
        all_rows.append(r)

    jobs = []
    for s in (seed, 123456, 987654):
        for suite, m, n in multi_seed_configs:
            for variant in ("qiskit_opt1_fwd", "pytket_dqc_exact"):
                for method in METHODS:
                    jobs.append(
                        {
                            "exp": f"exp4_seed_{s}",
                            "suite": suite,
                            "m": m,
                            "qpu_size": n // m,
                            "n": n,
                            "variant": variant,
                            "methods": [method],
                            "seed": s,
                            "extract_timeout": None,
                        }
                    )

    out_path = AUDITS_RESULTS_DIR / "exp4_reproducibility.csv"
    if workers <= 1:
        for idx, job in enumerate(jobs, start=1):
            all_rows.extend(_dispatch_worker_subprocess(job))
            if idx % 10 == 0 or idx == len(jobs):
                print(f"  [Exp 4] Progress: {idx}/{len(jobs)} jobs")
                _write_csv_rows(out_path, _sort_rows(all_rows))
    else:
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futs = [pool.submit(_dispatch_worker_subprocess, job) for job in jobs]
            for idx, fut in enumerate(as_completed(futs), start=1):
                new_rows = fut.result()
                all_rows.extend(new_rows)
                if idx % 10 == 0 or idx == len(jobs) or any(r["method"] in ("GCP-S", "GCP-E") for r in new_rows):
                    print(f"  [Exp 4] Progress: {idx}/{len(jobs)} jobs")
                    _write_csv_rows(out_path, _sort_rows(all_rows))
            pool.shutdown(wait=True)
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    all_rows = _sort_rows(all_rows)
    _write_csv_rows(out_path, all_rows)
    print(f"[Exp 4] Saved {len(all_rows)} rows to {out_path}")
    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run non-core QFT transpiler experiments.")
    parser.add_argument(
        "--exp",
        choices=["0", "1", "2", "3", "4", "core", "audits", "main", "all"],
        default="all",
        help="Which experiment stage or suite ('core', 'audits', 'main', 'all') to run.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated list of seeds for multi-run Exp 2 (defaults to --seed).",
    )
    parser.add_argument("--extract-timeout", type=float, default=180.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker-job", type=str, default=None)
    parser.add_argument("--core-worker-job", type=str, default=None)
    args = parser.parse_args()

    if args.worker_job is not None:
        logging.getLogger().setLevel(logging.WARNING)
        _run_single_worker_job(args.worker_job)
        return

    if args.core_worker_job is not None:
        logging.getLogger().setLevel(logging.WARNING)
        _run_core_worker_job(args.core_worker_job)
        return

    seeds = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else [args.seed]
    )
    _ensure_pythonhashseed(seeds[0])
    logging.getLogger().setLevel(logging.WARNING)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    AUDITS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    baselines: dict[tuple, dict[str, Any]] = dict(load_core_baselines(REPO_ROOT))
    baselines.update(load_matched_core_baselines())

    t0 = time.time()
    exp1_rows: list[dict[str, Any]] = []
    exp2_rows: list[dict[str, Any]] = []

    if args.exp == "core":
        run_core_baselines(
            seeds,
            extract_timeout=args.extract_timeout,
            workers=args.workers,
            resume=args.resume,
        )
        print(f"Core baselines completed in {time.time() - t0:.2f}s.")
        return

    if args.exp in ("0", "audits", "all"):
        run_exp0(args.seed)
    if args.exp in ("1", "audits", "all"):
        exp1_rows = run_exp1(args.seed, baselines, resume=args.resume)
    elif (AUDITS_RESULTS_DIR / "exp1_variants.csv").exists():
        exp1_rows = _load_existing_csv(AUDITS_RESULTS_DIR / "exp1_variants.csv")

    if args.exp in ("2", "main", "all"):
        exp2_rows = run_exp2(
            seeds,
            baselines,
            exp1_rows,
            extract_timeout=args.extract_timeout,
            workers=args.workers,
            resume=args.resume,
        )
    elif (RESULTS_DIR / "exp2_scaling.csv").exists():
        exp2_rows = _load_existing_csv(RESULTS_DIR / "exp2_scaling.csv")

    if args.exp in ("3", "main", "all"):
        run_exp3(exp1_rows, exp2_rows)

    if args.exp in ("4", "audits", "all"):
        run_exp4(args.seed, workers=args.workers)

    print(f"All requested experiments completed in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
