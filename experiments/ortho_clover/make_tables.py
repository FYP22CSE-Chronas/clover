from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import load_config
from data.csv_source import load_csv_hierarchy
from experiments.ortho_clover.basis import (
    build_hierarchy_basis,
    covariance_identifiability,
    verify_basis_invariants,
)
from experiments.ortho_clover.bench import _load_dataset_config
from experiments.ortho_clover.stats_report import summarize_files

RESULTS_DIR = Path("experiments/ortho_clover/results")
TABLES_DIR = Path("experiments/ortho_clover/tables")
DOC_TABLES_DIR = Path("docs/ortho_clover/tables")

METHODS = [
    ("ets_bu", "AutoETS-BU"),
    ("ets_mint", "AutoETS-MinT"),
    ("ets_permbu", "AutoETS-PermBU"),
    ("hiere2e", "HierE2E"),
    ("base", "CLOVER"),
    ("ric_tree", "EmpCorr"),
    ("ortho_dsf", "ORCHID"),
]

DATASETS = [
    ("labour", "Labour (roll-4)"),
    ("prison", "Prison"),
    ("aus_retail", "AusRetail (roll-4)"),
    ("tourism_small", "Tourism-S"),
    ("tourism_large", "Tourism-L (roll-4)"),
    ("traffic", "Traffic (roll-7)"),
    ("wiki2", "Wiki2 (roll-4)"),
    ("synthetic_ric", "Synthetic-RIC"),
]


def _load_all() -> dict[tuple[str, str], list[dict]]:
    by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for fname in (
        "roll_main.jsonl",
        "roll_large.jsonl",
        "roll_dsf.jsonl",
        "roll_dsf_large.jsonl",
        "baselines.jsonl",
    ):
        p = RESULTS_DIR / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by[(r["dataset"], r["variant"])].append(r)
    return by


def _fmt_val(val: float, metric: str) -> str:
    if metric == "scrps":
        return f"{val:.4f}"
    if val >= 100.0:
        return f"{val:.1f}"
    if val >= 10.0:
        return f"{val:.2f}"
    return f"{val:.3f}"


def build_sota_table(
    by: dict[tuple[str, str], list[dict]], metric: str
) -> tuple[str, str]:
    """Return (markdown_table, latex_table) for `metric` in ('scrps', 'energy')."""
    col_names = [lbl for _, lbl in METHODS]
    md_lines = [
        "| Dataset | " + " | ".join(col_names) + " |",
        "|---|" + "|".join(["---:"] * len(METHODS)) + "|",
    ]
    tex_cols = "l" + "r" * len(METHODS)
    tex_lines = [
        f"\\begin{{tabular}}{{{tex_cols}}}",
        "\\toprule",
        "Dataset & " + " & ".join(col_names) + " \\\\",
        "\\midrule",
    ]
    ranks: dict[str, list[float]] = {k: [] for k, _ in METHODS}

    for ds, ds_label in DATASETS:
        vals: dict[str, float | None] = {}
        for key, _ in METHODS:
            recs = by.get((ds, key), [])
            if not recs:
                vals[key] = None
            elif metric == "scrps":
                vals[key] = float(np.mean([r["scrps"]["Overall"] for r in recs]))
            else:
                vals[key] = float(np.mean([r["energy"] for r in recs]))

        present = [(k, v) for k, v in vals.items() if v is not None]
        if not present:
            continue
        sorted_vals = sorted(present, key=lambda kv: kv[1])
        best_key = sorted_vals[0][0]
        second_key = sorted_vals[1][0] if len(sorted_vals) > 1 else None
        for r_idx, (k, _) in enumerate(sorted_vals, start=1):
            ranks[k].append(float(r_idx))

        md_cells, tex_cells = [], []
        for key, _ in METHODS:
            v = vals[key]
            if v is None:
                md_cells.append("—")
                tex_cells.append("--")
                continue
            s = _fmt_val(v, metric)
            if key == best_key:
                md_cells.append(f"**{s}**")
                tex_cells.append(f"\\textbf{{{s}}}")
            elif key == second_key:
                md_cells.append(f"*{s}*")
                tex_cells.append(f"\\underline{{{s}}}")
            else:
                md_cells.append(s)
                tex_cells.append(s)

        md_lines.append(f"| {ds_label} | " + " | ".join(md_cells) + " |")
        tex_lines.append(f"{ds_label} & " + " & ".join(tex_cells) + " \\\\")

    avg_ranks = [f"{np.mean(ranks[k]):.2f}" if ranks[k] else "—" for k, _ in METHODS]
    best_r = min(float(x) for x in avg_ranks if x != "—")
    tex_ranks = [
        f"\\textbf{{{x}}}" if x != "—" and float(x) == best_r else x.replace("—", "--")
        for x in avg_ranks
    ]
    md_lines.append("| **Avg. Rank** | " + " | ".join(avg_ranks) + " |")
    tex_lines.extend(
        [
            "\\midrule",
            "Avg.\\ Rank & " + " & ".join(tex_ranks) + " \\\\",
            "\\bottomrule",
            "\\end{tabular}",
        ]
    )
    return "\n".join(md_lines), "\n".join(tex_lines)


def build_identifiability_table() -> str:
    """Table 1: Exact Theorem 1 covariance nullspace & basis zero-leakage audit."""
    ds_list = [
        ("labour", "Labour"),
        ("prison", "Prison"),
        ("tourism_small", "Tourism-S"),
        ("tourism_large", "Tourism-L"),
        ("traffic", "Traffic"),
        ("wiki2", "Wiki2"),
        ("police", "Police"),
        ("aus_retail", "AusRetail"),
        ("us_deaths", "US-Deaths"),
    ]
    lines = [
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Dataset & $N_b$ & $N_a$ & $\\mathrm{rk}(A)$ & $\\dim(\\ker A)$ & "
        "Off-Diag & Nullspace & Unid.\\ \\% \\\\",
        "\\midrule",
    ]
    for name, label in ds_list:
        cfg = load_config(name)
        ds = load_csv_hierarchy(cfg.data)
        rep = covariance_identifiability(ds.S)
        basis = build_hierarchy_basis(ds.S, level_slices=ds.level_slices)
        inv = verify_basis_invariants(ds.S, basis, level_slices=ds.level_slices)
        assert inv["level_leakage"] < 1e-12
        lines.append(
            f"{label} & {rep.n_bottom} & {rep.n_agg} & {rep.rank_agg} & "
            f"{rep.contrast_dim} & {rep.offdiag_dof:,} & {rep.nullspace_dim:,} & "
            f"{100.0 * rep.unidentified_offdiag_frac:.2f}\\% \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def build_ablation_table() -> str:
    """Table 2: Eight-arm mechanism ablation across Labour, Prison, Traffic, Synth-RIC."""
    rows: list[dict] = []
    for fname in (
        "gonogo_v2_3ds.jsonl",
        "gonogo_v2_traffic.jsonl",
        "dsf_diagnostic.jsonl",
    ):
        p = RESULTS_DIR / fname
        if p.exists():
            rows.extend(
                json.loads(line)
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
    # Also include seeds 0..2 of synthetic_ric ortho_dsf from roll_dsf.jsonl.
    dsf_roll = RESULTS_DIR / "roll_dsf.jsonl"
    if dsf_roll.exists():
        for line in dsf_roll.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if (
                r["dataset"] == "synthetic_ric"
                and r["variant"] == "ortho_dsf"
                and r["seed"] in (0, 1, 2)
            ):
                r = dict(r)
                r["variant"] = "ortho_dsf_shared"
                rows.append(r)

    arms = [
        ("base", "CLOVER (Base)"),
        ("base_dsf", "+ DSF Only (no $Q$)"),
        ("base_es", "+ ES Only (no $Q$)"),
        ("ortho_hcrps", "+ $Q$ Only ($\\lambda=0$)"),
        ("ortho_k0", "ORCHID, $K_{\\text{sub}}=0$"),
        ("ortho_level", "ORCHID, Level In"),
        ("ortho", "ORCHID, w/o DSF (Gauss)"),
        ("ortho_dsf_shared", "\\textbf{ORCHID (Full Sklar-DSF)}"),
    ]
    ds_cols = [
        ("labour", "Labour"),
        ("prison", "Prison"),
        ("traffic", "Traffic"),
        ("synthetic_ric", "Synth-RIC"),
    ]
    lines = [
        "\\begin{tabular}{l" + "rr" * len(ds_cols) + "}",
        "\\toprule",
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{lbl}}}" for _, lbl in ds_cols)
        + " \\\\",
        " ".join(
            f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ds_cols))
        ),
        "Variant & " + " & ".join(["sCRPS & ES"] * len(ds_cols)) + " \\\\",
        "\\midrule",
    ]
    # Precompute best per column.
    best_sc: dict[str, float] = {}
    best_es: dict[str, float] = {}
    grid: dict[tuple[str, str], tuple[float, float]] = {}
    for var, _ in arms:
        for ds, _ in ds_cols:
            sub = [r for r in rows if r["dataset"] == ds and r["variant"] == var]
            if not sub:
                continue
            sc = float(np.mean([r["scrps"]["Overall"] for r in sub]))
            es = float(np.mean([r["energy"] for r in sub]))
            grid[(var, ds)] = (sc, es)
            best_sc[ds] = min(best_sc.get(ds, float("inf")), sc)
            best_es[ds] = min(best_es.get(ds, float("inf")), es)

    for var, label in arms:
        cells = []
        for ds, _ in ds_cols:
            sc, es = grid[(var, ds)]
            sc_s = (
                f"{sc:.4f}" if ds != "labour" and ds != "synthetic_ric" else f"{sc:.5f}"
            )
            es_s = f"{es:.3f}" if es < 1.0 else f"{es:.2f}"
            if abs(sc - best_sc[ds]) < 1e-12:
                sc_s = f"\\textbf{{{sc_s}}}"
            if abs(es - best_es[ds]) < 1e-12:
                es_s = f"\\textbf{{{es_s}}}"
            cells.extend([sc_s, es_s])
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def build_holm_table() -> str:
    """Table 3: Paired Wilcoxon + Holm-Bonferroni significance across all 8 benchmarks."""
    files = [
        str(RESULTS_DIR / "roll_main.jsonl"),
        str(RESULTS_DIR / "roll_large.jsonl"),
        str(RESULTS_DIR / "roll_dsf.jsonl"),
        str(RESULTS_DIR / "roll_dsf_large.jsonl"),
    ]
    sc_list = {
        e["dataset"]: e for e in summarize_files(files, ["ortho_dsf"], metric="scrps")
    }
    en_list = {
        e["dataset"]: e for e in summarize_files(files, ["ortho_dsf"], metric="energy")
    }
    va_list = {
        e["dataset"]: e for e in summarize_files(files, ["ortho_dsf"], metric="variogram")
    }
    lines = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Dataset & Orig. & $N$ & sCRPS $\\Delta\\%$ & Wins & $p_{\\text{Holm}}$ & "
        "ES $\\Delta\\%$ & Wins & $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    for ds, label in DATASETS:
        if ds not in sc_list:
            continue
        s, e = sc_list[ds], en_list[ds]
        _ = va_list.get(ds)
        s_star = "$^{*}$" if s["p_holm"] < 0.05 else ""
        e_star = "$^{*}$" if e["p_holm"] < 0.05 else ""
        lines.append(
            f"{label} & {s['origins']} & {s['n']} & "
            f"{s['delta_pct']:+.2f}\\% & {s['wins']}/{s['n']} & "
            f"{s['p_holm']:.4f}{s_star} & "
            f"{e['delta_pct']:+.2f}\\% & {e['wins']}/{e['n']} & "
            f"{e['p_holm']:.4f}{e_star} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def build_synth3_table() -> str:
    """Table 4: 3-Regime synthetic correlation-recovery proof-of-concept."""
    p = RESULTS_DIR / "synth_3regime.jsonl"
    rows = [
        json.loads(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    regimes = [
        ("synth_neg", "Regime A: Substitution ($\\rho_{\\text{pair}}=-0.65$)"),
        ("synth_pos", "Regime B: Common Shock ($\\rho_{\\text{grp}}=+0.65$)"),
        ("synth_mixed", "Regime C: Mixed ($-0.45$ / $+0.45$)"),
    ]
    vars_order = [
        ("base", "CLOVER"),
        ("base_es", "CLOVER+ES"),
        ("ortho_k0", "ORCHID ($K=0$)"),
        ("ortho", "ORCHID"),
    ]
    lines = [
        "\\begin{tabular}{l" + "rr" * len(vars_order) + "}",
        "\\toprule",
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{lbl}}}" for _, lbl in vars_order)
        + " \\\\",
        " ".join(
            f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(vars_order))
        ),
        "Regime & " + " & ".join(["sCRPS & ES"] * len(vars_order)) + " \\\\",
        "\\midrule",
    ]
    for reg, lbl in regimes:
        scs = {
            v: float(
                np.mean(
                    [
                        r["scrps"]["Overall"]
                        for r in rows
                        if r["dataset"] == reg and r["variant"] == v
                    ]
                )
            )
            for v, _ in vars_order
        }
        ess = {
            v: float(
                np.mean(
                    [
                        r["energy"]
                        for r in rows
                        if r["dataset"] == reg and r["variant"] == v
                    ]
                )
            )
            for v, _ in vars_order
        }
        b_sc, b_es = min(scs.values()), min(ess.values())
        cells = []
        for v, _ in vars_order:
            s_str = f"{scs[v]:.5f}"
            e_str = f"{ess[v]:.4f}"
            if abs(scs[v] - b_sc) < 1e-12:
                s_str = f"\\textbf{{{s_str}}}"
            if abs(ess[v] - b_es) < 1e-12:
                e_str = f"\\textbf{{{e_str}}}"
            cells.extend([s_str, e_str])
        lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def _level_keys(rec: dict) -> tuple[str, str]:
    """Return (top_level_key, bottom_level_key) from a record's calibration dict."""
    cal = rec["calibration"]
    keys = list(cal.keys())
    return keys[0], keys[-1]


def build_per_level_table(by: dict[tuple[str, str], list[dict]]) -> str:
    """Table 5: Per-level sCRPS (Top/Bottom), Spread/RMSE ratio, and Variogram."""
    lines = [
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Dataset & Model & Top sCRPS & Bot sCRPS & "
        "Top Spr/RMSE & Bot Spr/RMSE & Variogram \\\\",
        "\\midrule",
    ]
    for idx, (ds, label) in enumerate(DATASETS):
        b_recs = by.get((ds, "base"), [])
        o_recs = by.get((ds, "ortho_dsf"), [])
        if not b_recs or not o_recs:
            continue
        top_k, bot_k = _level_keys(o_recs[0])

        def _stats(
            recs: list[dict], tk: str = top_k, bk: str = bot_k
        ) -> tuple[float, float, float, float, float]:
            t_sc = float(np.mean([r["scrps"][tk] for r in recs]))
            b_sc = float(np.mean([r["scrps"][bk] for r in recs]))
            t_sr = float(np.mean([r["calibration"][tk]["spread_rmse"] for r in recs]))
            b_sr = float(np.mean([r["calibration"][bk]["spread_rmse"] for r in recs]))
            vario = float(np.mean([r["variogram"] for r in recs]))
            return t_sc, b_sc, t_sr, b_sr, vario

        b_vals = _stats(b_recs)
        o_vals = _stats(o_recs)

        def _fmt_sc(x: float) -> str:
            return f"{x:.4f}"

        def _fmt_v(x: float) -> str:
            if x >= 100.0:
                return f"{x:,.1f}"
            if x >= 10.0:
                return f"{x:.2f}"
            return f"{x:.3f}"

        def _bold_if(s: str, cond: bool) -> str:
            return f"\\textbf{{{s}}}" if cond else s

        # Better = lower for sCRPS/Variogram, closer to 1.0 for Spread/RMSE.
        b_t_sc = _bold_if(_fmt_sc(b_vals[0]), b_vals[0] < o_vals[0])
        o_t_sc = _bold_if(_fmt_sc(o_vals[0]), o_vals[0] <= b_vals[0])
        b_b_sc = _bold_if(_fmt_sc(b_vals[1]), b_vals[1] < o_vals[1])
        o_b_sc = _bold_if(_fmt_sc(o_vals[1]), o_vals[1] <= b_vals[1])
        b_t_sr = _bold_if(f"{b_vals[2]:.2f}", abs(b_vals[2] - 1.0) < abs(o_vals[2] - 1.0))
        o_t_sr = _bold_if(
            f"{o_vals[2]:.2f}", abs(o_vals[2] - 1.0) <= abs(b_vals[2] - 1.0)
        )
        b_b_sr = _bold_if(f"{b_vals[3]:.2f}", abs(b_vals[3] - 1.0) < abs(o_vals[3] - 1.0))
        o_b_sr = _bold_if(
            f"{o_vals[3]:.2f}", abs(o_vals[3] - 1.0) <= abs(b_vals[3] - 1.0)
        )
        b_va = _bold_if(_fmt_v(b_vals[4]), b_vals[4] < o_vals[4])
        o_va = _bold_if(_fmt_v(o_vals[4]), o_vals[4] <= b_vals[4])

        lines.append(
            f"{label} & CLOVER & {b_t_sc} & {b_b_sc} & {b_t_sr} & {b_b_sr} & {b_va} \\\\"
        )
        lines.append(
            f" & \\textbf{{ORCHID}} & {o_t_sc} & {o_b_sc} & "
            f"{o_t_sr} & {o_b_sr} & {o_va} \\\\"
        )
        if idx < len(DATASETS) - 1:
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def build_datasets_runtime_table(by: dict[tuple[str, str], list[dict]]) -> str:
    """Table 6: Dataset specifications, parameter counts, and wall-clock runtimes."""
    lines = [
        "\\begin{tabular}{lrrrrrrrrrrr}",
        "\\toprule",
        " & & & & & & \\multicolumn{2}{c}{Params (k)} & "
        "\\multicolumn{4}{c}{Wall-Clock Time (s / seed)} \\\\",
        "\\cmidrule(lr){7-8} \\cmidrule(lr){9-12}",
        "Dataset & $T$ & $L$ & $H$ & $N_b$ & $N_a$ & "
        "CLOV. & ORCH. & MinT & HierE2E & CLOV. & ORCH. \\\\",
        "\\midrule",
    ]
    for ds, label in DATASETS:
        cfg = _load_dataset_config(ds, origins=None, overrides=[])
        data = load_csv_hierarchy(cfg.data)
        t_len = int(data.bottom.shape[0])
        n_total, n_b = data.S.shape
        n_a = n_total - n_b

        def _mean_sec(var: str, dkey: str = ds) -> str:
            recs = by.get((dkey, var), [])
            if not recs:
                return "--"
            val = float(np.mean([r["seconds"] for r in recs]))
            return f"{val:.1f}" if val < 100.0 else f"{val:.0f}"

        def _params_k(var: str, dkey: str = ds) -> str:
            recs = by.get((dkey, var), [])
            if not recs or "n_params" not in recs[0]:
                return "--"
            return f"{recs[0]['n_params'] / 1000.0:.1f}"

        lines.append(
            f"{label} & {t_len} & {cfg.data.input_size} & {cfg.data.h} & "
            f"{n_b} & {n_a} & {_params_k('base')} & {_params_k('ortho_dsf')} & "
            f"{_mean_sec('ets_mint')} & {_mean_sec('hiere2e')} & "
            f"{_mean_sec('base')} & {_mean_sec('ortho_dsf')} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def build_sota_std_table(by: dict[tuple[str, str], list[dict]]) -> str:
    """Table 7: Multi-seed mean +- std across all neural methods (sCRPS & Energy)."""
    neural = [
        ("hiere2e", "HierE2E"),
        ("base", "CLOVER"),
        ("ric_tree", "EmpCorr"),
        ("ortho_dsf", "ORCHID"),
    ]
    lines = [
        "\\begin{tabular}{l" + "rr" * len(neural) + "}",
        "\\toprule",
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{lbl}}}" for _, lbl in neural)
        + " \\\\",
        " ".join(
            f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(neural))
        ),
        "Dataset & "
        + " & ".join(["sCRPS ($\\pm$sd) & ES ($\\pm$sd)"] * len(neural))
        + " \\\\",
        "\\midrule",
    ]
    for ds, label in DATASETS:
        cells = []
        for var, _ in neural:
            recs = by.get((ds, var), [])
            if not recs:
                cells.extend(["--", "--"])
                continue
            sc_arr = np.array([r["scrps"]["Overall"] for r in recs], dtype=float)
            es_arr = np.array([r["energy"] for r in recs], dtype=float)
            sc_m, sc_s = (
                float(sc_arr.mean()),
                float(sc_arr.std(ddof=1)) if len(sc_arr) > 1 else 0.0,
            )
            es_m, es_s = (
                float(es_arr.mean()),
                float(es_arr.std(ddof=1)) if len(es_arr) > 1 else 0.0,
            )
            sc_fmt = f"{sc_m:.4f}$\\pm${sc_s:.4f}"
            if es_m >= 10.0:
                es_fmt = f"{es_m:.2f}$\\pm${es_s:.2f}"
            else:
                es_fmt = f"{es_m:.3f}$\\pm${es_s:.3f}"
            cells.extend([sc_fmt, es_fmt])
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def build_gauss_vs_dsf_table(by: dict[tuple[str, str], list[dict]]) -> str:
    """Table 8: Direct 8-benchmark rolling comparison of ORCHID (Gauss) vs ORCHID-DSF."""
    lines = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Overall sCRPS} & \\multicolumn{2}{c}{Bottom Energy} & "
        "\\multicolumn{2}{c}{Variogram} & \\multicolumn{2}{c}{Bot Cov80} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}",
        "Dataset & Gauss & Sklar-DSF & Gauss & Sklar-DSF & "
        "Gauss & Sklar-DSF & Gauss & Sklar-DSF \\\\",
        "\\midrule",
    ]
    for ds, label in DATASETS:
        g_recs = by.get((ds, "ortho"), [])
        d_recs = by.get((ds, "ortho_dsf"), [])
        if not g_recs or not d_recs:
            continue
        _, bk = _level_keys(d_recs[0])
        g_sc = float(np.mean([r["scrps"]["Overall"] for r in g_recs]))
        d_sc = float(np.mean([r["scrps"]["Overall"] for r in d_recs]))
        g_es = float(np.mean([r["energy"] for r in g_recs]))
        d_es = float(np.mean([r["energy"] for r in d_recs]))
        g_va = float(np.mean([r["variogram"] for r in g_recs]))
        d_va = float(np.mean([r["variogram"] for r in d_recs]))
        g_bc = float(np.mean([r["calibration"][bk]["cov80"] for r in g_recs]))
        d_bc = float(np.mean([r["calibration"][bk]["cov80"] for r in d_recs]))

        def _f_es(v: float) -> str:
            return f"{v:.2f}" if v >= 10.0 else f"{v:.3f}"

        def _f_va(v: float) -> str:
            if v >= 100.0:
                return f"{v:,.1f}"
            return f"{v:.2f}" if v >= 10.0 else f"{v:.3f}"

        def _b(s: str, win: bool) -> str:
            return f"\\textbf{{{s}}}" if win else s

        lines.append(
            f"{label} & {_b(f'{g_sc:.4f}', g_sc < d_sc)} & "
            f"{_b(f'{d_sc:.4f}', d_sc <= g_sc)} & "
            f"{_b(_f_es(g_es), g_es < d_es)} & {_b(_f_es(d_es), d_es <= g_es)} & "
            f"{_b(_f_va(g_va), g_va < d_va)} & {_b(_f_va(d_va), d_va <= g_va)} & "
            f"{_b(f'{g_bc:.3f}', abs(g_bc - 0.8) < abs(d_bc - 0.8))} & "
            f"{_b(f'{d_bc:.3f}', abs(d_bc - 0.8) <= abs(g_bc - 0.8))} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def main() -> None:
    by = _load_all()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DOC_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, str] = {
        "table1_identifiability.tex": build_identifiability_table(),
        "table2_ablation.tex": build_ablation_table(),
        "table3_holm_stats.tex": build_holm_table(),
        "table4_synth3.tex": build_synth3_table(),
        "table5_per_level.tex": build_per_level_table(by),
        "table6_datasets_runtime.tex": build_datasets_runtime_table(by),
        "table7_sota_std.tex": build_sota_std_table(by),
        "table8_gauss_vs_dsf.tex": build_gauss_vs_dsf_table(by),
    }
    for metric, title in (("scrps", "Overall sCRPS"), ("energy", "Bottom Energy Score")):
        md, tex = build_sota_table(by, metric)
        outputs[f"main_{metric}.tex"] = tex
        print(f"\n### {title}\n{md}")

    for name, content in outputs.items():
        (TABLES_DIR / name).write_text(content + "\n", encoding="utf-8")
        shutil.copyfile(TABLES_DIR / name, DOC_TABLES_DIR / name)
    print(f"\nwrote {len(outputs)} LaTeX tables to {DOC_TABLES_DIR}")


if __name__ == "__main__":
    main()
