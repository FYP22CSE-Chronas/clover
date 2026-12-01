"""Turn the paper benchmark into every table, figure and quoted number.

    python scripts/paper_analysis.py

Reads results/paper/runs.jsonl (scripts/bench_paper.py) and
results/paper/marginal_diagnostics*.csv (scripts/marginal_diagnostics.py), and
writes docs/paper/tables/*.tex, docs/paper/figures/*.pdf and
docs/paper/data/numbers.json. No number in the paper is typed by hand.

Statistics (Demsar 2006 for the multi-dataset part):
  * official origin: paired Wilcoxon over seeds, Holm across all tests;
  * rolling origins: Delta% = ratio of grand means minus one, with a
    hierarchical bootstrap CI (resample origins, then seeds, keeping pairs);
  * ranking: Friedman over (dataset, origin) blocks, Nemenyi critical difference.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RUNS = os.path.join(ROOT, "results", "paper", "runs.jsonl")
DIAG = os.path.join(ROOT, "results", "paper", "marginal_diagnostics.csv")
DIAG_SUMMARY = os.path.join(ROOT, "results", "paper", "marginal_diagnostics_summary.csv")
OUT = os.path.join(ROOT, "docs", "paper")
TABLES, FIGURES, DATA = (os.path.join(OUT, d) for d in ("tables", "figures", "data"))

DATASETS = ["labour", "prison", "tourism_small", "wiki2", "traffic", "tourism_large"]
DS_LABEL = {
    "labour": "Labour", "prison": "Prison", "tourism_small": "Tourism-S",
    "wiki2": "Wiki2", "traffic": "Traffic", "tourism_large": "Tourism-L",
}
BASE = "gaussian"
HEADS = ["gaussian", "skew_t", "gmm", "dsf", "spline_idio", "spline_copula", "dsf_copula"]
HEAD_LABEL = {
    "gaussian": "Gaussian (CLOVER)", "skew_t": "Skew-$t$", "gmm": "Gaussian mixture",
    "dsf": "DSF", "spline_idio": "Spline (idio.)", "spline_copula": "Spline copula",
    "dsf_copula": "DSF copula", "dsf_k4": "DSF, $K_f{=}4$", "dsf_k16": "DSF, $K_f{=}16$",
}
PLAIN_LABEL = {
    "gaussian": "Gaussian", "skew_t": "Skew-t", "gmm": "Gaussian mixture",
    "dsf": "DSF", "spline_idio": "Spline (idiosyncratic)",
    "spline_copula": "Spline copula", "dsf_copula": "DSF copula",
}
FAMILY = {
    "skew_t": "Parametric", "gmm": "Parametric",
    "dsf": "Learned, idiosyncratic", "spline_idio": "Learned, idiosyncratic",
    "spline_copula": "Learned, copula", "dsf_copula": "Learned, copula",
}
# Validated categorical slots 1-3 (dataviz reference palette, light mode).
FAMILY_COLOR = {
    "Parametric": "#257de0", "Learned, idiosyncratic": "#f47230",
    "Learned, copula": "#00b894",
}
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
NORMAL_L_KURTOSIS = 30.0 * np.arctan(np.sqrt(2.0)) / np.pi - 9.0
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
               8: 3.031, 9: 3.102}  # Demsar (2006), Table 5(a)


# ----------------------------------------------------------------------- loading
def load_runs() -> pd.DataFrame:
    rows = []
    with open(RUNS, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    flat = []
    for r in rows:
        base = {k: r[k] for k in ("dataset", "head", "seed", "origin_offset")}
        base.update(
            overall=r["scrps"]["Overall"], energy=r["energy"], variogram=r["variogram"],
            pit_ks=r["pit_ks"], n_params=r["n_params"], seconds=r["seconds"],
            best_step=r["best_step"],
        )
        for level, v in r["scrps"].items():
            base[f"scrps::{level}"] = v
        for q, by in r["tail_ql"].items():
            base[f"tail::{q}::Overall"] = by["Overall"]
        for c, by in r["coverage"].items():
            base[f"cov::{c}"] = by["Overall"]
        for k, v in r.get("mechanism", {}).items():
            base[f"mech::{k}"] = v
        flat.append(base)
    df = pd.DataFrame(flat)
    # Keep the last record of any duplicated job.
    return df.drop_duplicates(
        subset=["dataset", "head", "seed", "origin_offset"], keep="last"
    )


def load_pits() -> dict:
    """(dataset, head) -> list of PIT arrays [Nb, h], one per (origin, seed)."""
    out = defaultdict(list)
    with open(RUNS, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            if "pit_bottom" in r:
                out[(r["dataset"], r["head"])].append(np.asarray(r["pit_bottom"]))
    return out


# ------------------------------------------------------------------ statistics
def holm(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def paired(df: pd.DataFrame, dataset: str, head: str, metric: str, origin=None):
    """Aligned (head, base) values over shared (origin, seed) cells."""
    sub = df[df.dataset == dataset]
    if origin is not None:
        sub = sub[sub.origin_offset == origin]
    a = sub[sub["head"] == head].set_index(["origin_offset", "seed"])[metric]
    b = sub[sub["head"] == BASE].set_index(["origin_offset", "seed"])[metric]
    idx = a.index.intersection(b.index)
    return a.loc[idx], b.loc[idx]


def hier_bootstrap_delta(a: pd.Series, b: pd.Series, n_boot=4000, seed=0):
    """Delta% = mean(a)/mean(b) - 1 with a CI from resampling origins then seeds."""
    rng = np.random.default_rng(seed)
    origins = sorted(set(a.index.get_level_values(0)))
    groups = {
        o: (a.xs(o, level=0).to_numpy(), b.xs(o, level=0).to_numpy()) for o in origins
    }
    point = 100 * (a.mean() / b.mean() - 1)
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(origins, size=len(origins))
        sa = sb = 0.0
        n = 0
        for o in pick:
            ga, gb = groups[o]
            idx = rng.integers(len(ga), size=len(ga))
            sa += ga[idx].sum()
            sb += gb[idx].sum()
            n += len(ga)
        deltas.append(100 * (sa / sb - 1))
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return float(point), float(lo), float(hi)


def friedman_nemenyi(df: pd.DataFrame, heads: list[str]):
    """Average ranks over (dataset, origin) blocks of seed-mean overall sCRPS."""
    cell = df[df["head"].isin(heads)].groupby(
        ["dataset", "origin_offset", "head"]
    ).overall.mean().unstack("head")
    cell = cell.dropna()[heads]
    ranks = cell.rank(axis=1)
    k, n = len(heads), len(cell)
    stat, p = stats.friedmanchisquare(*[cell[h] for h in heads])
    cd = NEMENYI_Q05[k] * math.sqrt(k * (k + 1) / (6 * n))
    return ranks.mean().to_dict(), float(stat), float(p), float(cd), n


# ---------------------------------------------------------------------- helpers
def fmt(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}f}"


def sig(p: float) -> str:
    return "$^{*}$" if p < 0.05 else ""


def write(name: str, text: str) -> None:
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, name), "w", encoding="utf-8") as handle:
        handle.write(text)


# ----------------------------------------------------------------------- tables
def table_datasets(numbers: dict) -> None:
    """Dataset facts and the per-dataset configuration, read from the configs."""
    from config import load_config
    from pipeline.runner import prepare

    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from bench_paper import ORIGINS

    data_lines = [
        r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
        r"dataset & freq. & $T$ & $\Na{+}\Nb$ & $\Nb$ & levels & $h$ & $L$ & "
        r"train windows & origins \\", r"\midrule",
    ]
    hp_lines = [
        r"\begin{tabular}{lrrrrrrrl}", r"\toprule",
        r"dataset & $C$ & dilations & mixer & $K$ & lr & steps & patience & scaler \\",
        r"\midrule",
    ]
    freq = {"labour": "monthly", "prison": "quarterly", "tourism_small": "quarterly",
            "wiki2": "daily", "traffic": "daily", "tourism_large": "monthly"}
    store = {}
    for d in DATASETS:
        cfg = load_config(d)
        ds, _, split = prepare(cfg)
        m, t = cfg.model, cfg.train
        store[d] = {"T": ds.n_steps, "N": ds.n_series, "Nb": ds.n_bottom,
                    "levels": len(ds.level_slices), "h": cfg.data.h,
                    "L": cfg.data.input_size, "train": len(split.train),
                    "val": len(split.val), "origins": ORIGINS[d]}
        data_lines.append(
            f"{DS_LABEL[d]} & {freq[d]} & {ds.n_steps} & {ds.n_series} & "
            f"{ds.n_bottom} & {len(ds.level_slices)} & {cfg.data.h} & "
            f"{cfg.data.input_size} & {len(split.train)} & {len(ORIGINS[d])} \\\\"
        )
        hp_lines.append(
            f"{DS_LABEL[d]} & {m.temp_conv_channels} & "
            f"[{','.join(str(x) for x in m.dilations)}] & {m.cross_series_hidden} & "
            f"{m.n_factors} & {t.learning_rate:g} & {t.max_steps} & "
            f"{t.early_stop_patience} & {t.scaler.replace('_', chr(92) + '_')} \\\\"
        )
    for lines, name in ((data_lines, "datasets.tex"), (hp_lines, "hparams.tex")):
        lines += [r"\bottomrule", r"\end{tabular}"]
        write(name, "\n".join(lines) + "\n")
    numbers["datasets"] = store


def table_nongauss(numbers: dict) -> None:
    s = pd.read_csv(DIAG_SUMMARY)
    s = s[s.dataset.isin(DATASETS)]
    lines = [
        r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
        r"dataset & level & series & $n$ & $\tilde\tau_3$ & $\tilde\tau_4$ "
        r"[95\% CI] & $\tau_4 > \tau_4^{\mathcal N}$ & $\tilde\kappa$ & "
        r"\multicolumn{2}{c}{reject (FDR 5\%)} \\",
        r"\cmidrule(lr){9-10}",
        r" & & & & & & & & DP & JB \\", r"\midrule",
    ]
    for d in DATASETS:
        for block in ("bottom", "aggregate"):
            r = s[(s.dataset == d) & (s.block == block)]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(
                f"{DS_LABEL[d] if block == 'bottom' else ''} & {block} & "
                f"{int(r.n_series)} & {int(r.n_resid)} & {r.median_l_skew:+.3f} & "
                f"{r.median_l_kurtosis:.3f} [{r.l_kurtosis_ci_lo:.3f}, "
                f"{r.l_kurtosis_ci_hi:.3f}] & "
                f"{100 * r.share_l_kurtosis_above_normal:.0f}\\% & "
                f"{r.median_excess_kurtosis:.2f} & "
                f"{100 * r.reject_rate:.0f}\\% & {100 * r.jb_reject_rate:.0f}\\% \\\\"
            )
            numbers.setdefault("nongauss", {}).setdefault(d, {})[block] = {
                k: float(r[k]) for k in (
                    "median_l_skew", "median_l_kurtosis", "l_kurtosis_ci_lo",
                    "l_kurtosis_ci_hi", "share_l_kurtosis_above_normal",
                    "median_excess_kurtosis", "reject_rate", "jb_reject_rate",
                    "median_skew", "share_skew_pos", "share_l_skew_pos",
                )
            }
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("nongauss.tex", "\n".join(lines) + "\n")


def table_official(df: pd.DataFrame, numbers: dict) -> None:
    """Origin 0, 12 seeds: the protocol of the original CLOVER evaluation."""
    first = {d: 0 for d in DATASETS}
    tests = []
    rows = []
    for d in DATASETS:
        for h in HEADS:
            a, b = paired(df, d, h, "overall", origin=first[d])
            if a.empty:
                continue
            row = {"dataset": d, "head": h, "mean": a.mean(), "sd": a.std(ddof=1),
                   "n": len(a)}
            if h != BASE:
                row["delta"] = 100 * (a.mean() / b.mean() - 1)
                row["wins"] = int((a < b).sum())
                row["p"] = float(stats.wilcoxon(a, b).pvalue) if len(a) >= 5 else 1.0
                tests.append(len(rows))
            rows.append(row)
    adj = holm([rows[i]["p"] for i in tests])
    for i, pa in zip(tests, adj, strict=True):
        rows[i]["p_holm"] = pa
    best = {}
    for d in DATASETS:
        cand = [r for r in rows if r["dataset"] == d]
        if cand:
            best[d] = min(cand, key=lambda r: r["mean"])["head"]
    lines = [
        r"\begin{tabular}{llrrrrr}", r"\toprule",
        r"dataset & model & sCRPS (mean $\pm$ sd) & $\Delta$ (\%) & wins & $p$ & "
        r"$p_{\mathrm{Holm}}$ \\", r"\midrule",
    ]
    for d in DATASETS:
        for r in [r for r in rows if r["dataset"] == d]:
            name = HEAD_LABEL[r["head"]]
            mean = fmt(r["mean"])
            if best.get(d) == r["head"]:
                mean = r"\textbf{" + mean + "}"
            first_col = DS_LABEL[d] if r["head"] == BASE else ""
            if r["head"] == BASE:
                lines.append(f"{first_col} & {name} & {mean} $\\pm$ {fmt(r['sd'])} & "
                             r"--- & --- & --- & --- \\")
            else:
                lines.append(
                    f"{first_col} & {name} & {mean} $\\pm$ {fmt(r['sd'])} & "
                    f"{r['delta']:+.2f} & {r['wins']}/{r['n']} & {r['p']:.3f} & "
                    f"{r['p_holm']:.3f}{sig(r['p_holm'])} \\\\"
                )
        lines.append(r"\midrule" if d != DATASETS[-1] else "")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("official.tex", "\n".join(x for x in lines if x) + "\n")
    numbers["official"] = rows


def table_rolling(df: pd.DataFrame, numbers: dict) -> dict:
    out = {}
    lines = [
        r"\begin{tabular}{l" + "r" * (len(HEADS) - 1) + "}", r"\toprule",
        "dataset (origins) & " + " & ".join(HEAD_LABEL[h] for h in HEADS[1:]) + r" \\",
        r"\midrule",
    ]
    for d in DATASETS:
        origins = sorted(df[df.dataset == d].origin_offset.unique())
        cells = []
        for h in HEADS[1:]:
            a, b = paired(df, d, h, "overall")
            if a.empty:
                cells.append("--")
                continue
            point, lo, hi = hier_bootstrap_delta(a, b)
            om = a.groupby(level=0).mean() < b.groupby(level=0).mean()
            out[(d, h)] = {"delta": point, "lo": lo, "hi": hi,
                           "origin_wins": int(om.sum()), "n_origins": len(om)}
            text = f"{point:+.1f}"
            if hi < 0:
                text = r"\textbf{" + text + "}"
            cells.append(f"{text} {{\\scriptsize[{lo:+.1f},{hi:+.1f}]}}")
        lines.append(f"{DS_LABEL[d]} ({len(origins)}) & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("rolling.tex", "\n".join(lines) + "\n")
    numbers["rolling"] = {f"{d}|{h}": v for (d, h), v in out.items()}
    return out


def table_ranks(df: pd.DataFrame, numbers: dict):
    ranks, stat, p, cd, n = friedman_nemenyi(df, HEADS)
    numbers["friedman"] = {"ranks": ranks, "chi2": stat, "p": p, "cd": cd, "blocks": n}
    return ranks, stat, p, cd, n


def table_levels(df: pd.DataFrame, numbers: dict) -> None:
    heads = ["skew_t", "dsf", "spline_copula"]
    lines = [r"\begin{tabular}{ll" + "r" * len(heads) + "}", r"\toprule",
             "dataset & level & " + " & ".join(HEAD_LABEL[h] for h in heads) + r" \\",
             r"\midrule"]
    store = {}
    for d in DATASETS:
        sub = df[df.dataset == d]
        levels = [c.split("::")[1] for c in sub.columns if c.startswith("scrps::")
                  and sub[c].notna().any()]
        for i, lvl in enumerate(levels):
            cells = []
            for h in heads:
                a, b = paired(df, d, h, f"scrps::{lvl}")
                v = 100 * (a.mean() / b.mean() - 1) if len(a) else float("nan")
                store[f"{d}|{lvl}|{h}"] = v
                cells.append(f"{v:+.1f}")
            short = lvl if len(lvl) <= 24 else "\\dots/" + lvl.split("/")[-1]
            lines.append(f"{DS_LABEL[d] if i == 0 else ''} & {short} & "
                         + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("levels.tex", "\n".join(lines) + "\n")
    numbers["levels"] = store


def table_tails_calibration(df: pd.DataFrame, numbers: dict) -> None:
    lines = [r"\begin{tabular}{l" + "rrrrr" + "}", r"\toprule",
             r"model & $\Delta\mathrm{QL}_{0.025}$ & $\Delta\mathrm{QL}_{0.975}$ & "
             r"cov.\ 80\% & cov.\ 95\% & PIT KS \\", r"\midrule"]
    store = {}
    for h in HEADS:
        sub = df[df["head"] == h]
        cells = []
        for q in ("0.025", "0.975"):
            ds = []
            for d in DATASETS:
                a, b = paired(df, d, h, f"tail::{q}::Overall")
                if len(a):
                    ds.append(100 * (a.mean() / b.mean() - 1))
            v = float(np.mean(ds)) if ds else float("nan")
            store[f"{h}|tail{q}"] = v
            cells.append("---" if h == BASE else f"{v:+.1f}")
        cov80 = sub.groupby("dataset")["cov::0.8"].mean().mean()
        cov95 = sub.groupby("dataset")["cov::0.95"].mean().mean()
        ks = sub.groupby("dataset")["pit_ks"].mean().mean()
        store[f"{h}|cov80"], store[f"{h}|cov95"], store[f"{h}|ks"] = cov80, cov95, ks
        lines.append(f"{HEAD_LABEL[h]} & " + " & ".join(cells)
                     + f" & {100 * cov80:.1f} & {100 * cov95:.1f} & {ks:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tails.tex", "\n".join(lines) + "\n")
    numbers["tails"] = store


def table_dependence(df: pd.DataFrame, numbers: dict) -> None:
    lines = [r"\begin{tabular}{l" + "r" * len(DATASETS) + "}", r"\toprule",
             "model & " + " & ".join(DS_LABEL[d] for d in DATASETS) + r" \\",
             r"\midrule"]
    store = {}
    for metric, label in (("energy", "energy score"), ("variogram", "variogram score")):
        lines.append(r"\multicolumn{" + str(len(DATASETS) + 1)
                     + r"}{l}{\emph{" + label + r", $\Delta$ (\%)}} \\")
        for h in HEADS[1:]:
            cells = []
            for d in DATASETS:
                a, b = paired(df, d, h, metric)
                v = 100 * (a.mean() / b.mean() - 1) if len(a) else float("nan")
                store[f"{metric}|{d}|{h}"] = v
                cells.append(f"{v:+.1f}")
            lines.append(f"{HEAD_LABEL[h]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("dependence.tex", "\n".join(lines) + "\n")
    numbers["dependence"] = store


def factorial(df: pd.DataFrame, numbers: dict) -> dict:
    """2x2: transform {dsf, spline} x placement {idio, copula}, per run cell."""
    cells = {"dsf": ("dsf", "dsf_copula"), "spline": ("spline_idio", "spline_copula")}
    store = {}
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"dataset & \multicolumn{2}{c}{DSF} & \multicolumn{2}{c}{spline} & "
             r"placement & transform \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r" & idio. & copula & idio. & copula & effect & effect \\", r"\midrule"]
    for d in DATASETS:
        sub = df[df.dataset == d].set_index(["origin_offset", "seed", "head"]).overall
        try:
            base = sub.xs(BASE, level="head")
            vals = {}
            for t, (idio, cop) in cells.items():
                vals[(t, "idio")] = 100 * (sub.xs(idio, level="head") / base - 1)
                vals[(t, "copula")] = 100 * (sub.xs(cop, level="head") / base - 1)
        except KeyError:
            continue
        frame = pd.DataFrame(vals).dropna()
        if frame.empty:
            continue
        placement = (frame[("dsf", "copula")] + frame[("spline", "copula")]
                     - frame[("dsf", "idio")] - frame[("spline", "idio")]) / 2
        transform = (frame[("spline", "idio")] + frame[("spline", "copula")]
                     - frame[("dsf", "idio")] - frame[("dsf", "copula")]) / 2
        inter = (frame[("dsf", "copula")] - frame[("dsf", "idio")]
                 - frame[("spline", "copula")] + frame[("spline", "idio")])
        res = {}
        for name, eff in (("placement", placement), ("transform", transform),
                          ("interaction", inter)):
            p = float(stats.wilcoxon(eff).pvalue) if len(eff) >= 5 else 1.0
            res[name] = {"mean": float(eff.mean()), "p": p, "n": len(eff)}
        res["cells"] = {f"{t}|{pl}": float(frame[(t, pl)].mean())
                        for t in ("dsf", "spline") for pl in ("idio", "copula")}
        store[d] = res
        c = res["cells"]
        lines.append(
            f"{DS_LABEL[d]} & {c['dsf|idio']:+.1f} & {c['dsf|copula']:+.1f} & "
            f"{c['spline|idio']:+.1f} & {c['spline|copula']:+.1f} & "
            f"{res['placement']['mean']:+.1f}{sig(res['placement']['p'])} & "
            f"{res['transform']['mean']:+.1f}{sig(res['transform']['p'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("factorial.tex", "\n".join(lines) + "\n")
    numbers["factorial"] = store
    return store


def table_mechanism(df: pd.DataFrame, numbers: dict) -> None:
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"dataset & $\tilde\rho$ Gauss. & $\tilde\rho$ DSF & "
             r"$\tilde\kappa_{T}$ DSF & $\tilde\kappa_{\mathrm{marg}}$ DSF & "
             r"$\tilde\kappa$ spline cop. & $\tilde\nu$ skew-$t$ \\", r"\midrule"]
    store = {}
    for d in DATASETS:
        sub = df[df.dataset == d]

        def med(h, k):
            col = f"mech::{k}"
            if col not in sub:
                return float("nan")
            return float(sub[sub["head"] == h][col].median())

        row = {
            "rho_gauss": med("gaussian", "rho_median"), "rho_dsf": med("dsf", "rho_median"),
            "kappa_warp_dsf": med("dsf", "warp_kurtosis_median"),
            "kappa_marg_dsf": med("dsf", "marginal_kurtosis_median"),
            "kappa_spline_cop": med("spline_copula", "marginal_kurtosis_median"),
            "nu_skew_t": med("skew_t", "nu_median"),
        }
        store[d] = row
        lines.append(
            f"{DS_LABEL[d]} & {row['rho_gauss']:.2f} & {row['rho_dsf']:.2f} & "
            f"{row['kappa_warp_dsf']:.2f} & {row['kappa_marg_dsf']:.2f} & "
            f"{row['kappa_spline_cop']:.2f} & {row['nu_skew_t']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("mechanism.tex", "\n".join(lines) + "\n")
    numbers["mechanism"] = store


def table_capacity(df: pd.DataFrame, numbers: dict) -> None:
    heads = ["dsf_k4", "dsf", "dsf_k16"]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"dataset & Gaussian & $K_f{=}4$ & $K_f{=}8$ & $K_f{=}16$ \\", r"\midrule"]
    store = {}
    for d in DATASETS:
        sub = df[(df.dataset == d) & (df.origin_offset == 0)]
        vals = {h: sub[sub["head"] == h].overall for h in [BASE, *heads]}
        if any(v.empty for v in vals.values()):
            continue
        means = {h: v.mean() for h, v in vals.items()}
        best = min(heads, key=lambda h: means[h])
        cells = []
        for h in [BASE, *heads]:
            text = f"{means[h]:.4f}"
            if h == best:
                text = r"\textbf{" + text + "}"
            cells.append(text)
        store[d] = {h: float(m) for h, m in means.items()}
        lines.append(f"{DS_LABEL[d]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("capacity.tex", "\n".join(lines) + "\n")
    numbers["capacity"] = store


def table_cost(df: pd.DataFrame, numbers: dict) -> None:
    lines = [r"\begin{tabular}{l" + "r" * len(HEADS) + "}", r"\toprule",
             "dataset & " + " & ".join(HEAD_LABEL[h] for h in HEADS) + r" \\",
             r"\midrule", r"\multicolumn{" + str(len(HEADS) + 1)
             + r"}{l}{\emph{parameters}} \\"]
    store = {}
    for d in DATASETS:
        sub = df[df.dataset == d]
        cells = [f"{int(sub[sub['head'] == h].n_params.median()):,}".replace(",", "{,}")
                 if (sub["head"] == h).any() else "--" for h in HEADS]
        lines.append(f"{DS_LABEL[d]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\multicolumn{" + str(len(HEADS) + 1)
                 + r"}{l}{\emph{training + scoring time, median seconds per run}} \\")
    for d in DATASETS:
        sub = df[df.dataset == d]
        cells = []
        for h in HEADS:
            v = sub[sub["head"] == h].seconds.median()
            store[f"{d}|{h}"] = float(v)
            cells.append(f"{v:.0f}")
        lines.append(f"{DS_LABEL[d]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("cost.tex", "\n".join(lines) + "\n")
    numbers["cost_seconds"] = store


def model_pit_stats(pits: dict, numbers: dict) -> None:
    """Tail exceedance and normal-score shape of bottom-level PITs, per head."""
    store = {}
    for (d, h), arrays in pits.items():
        allp = np.concatenate([a.ravel() for a in arrays])
        z = stats.norm.ppf(np.clip(allp, 1e-4, 1 - 1e-4))
        store[f"{d}|{h}"] = {
            "exceed_5pct": float(((allp < 0.025) | (allp > 0.975)).mean()),
            "below_2.5": float((allp < 0.025).mean()),
            "above_97.5": float((allp > 0.975).mean()),
            "inside_50": float(((allp > 0.25) & (allp < 0.75)).mean()),
            "z_excess_kurtosis": float(stats.kurtosis(z)),
            "z_skew": float(stats.skew(z)),
            "n": int(allp.size),
        }
    numbers["pit"] = store
    lines = [r"\begin{tabular}{l" + "rrr" * 1 + "rrr" + "}", r"\toprule",
             r"dataset & \multicolumn{3}{c}{Gaussian} & \multicolumn{3}{c}{DSF} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r" & outside 95\% & in 50\% & $\kappa(z)$ & outside 95\% & in 50\% & "
             r"$\kappa(z)$ \\", r"\midrule"]
    for d in DATASETS:
        g, f = store.get(f"{d}|gaussian"), store.get(f"{d}|dsf")
        if not g or not f:
            continue
        lines.append(
            f"{DS_LABEL[d]} & {100 * g['exceed_5pct']:.1f}\\% & "
            f"{100 * g['inside_50']:.1f}\\% & {g['z_excess_kurtosis']:.2f} & "
            f"{100 * f['exceed_5pct']:.1f}\\% & {100 * f['inside_50']:.1f}\\% & "
            f"{f['z_excess_kurtosis']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("pit.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------------- figures
def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.dpi": 300,
    })
    return plt


def _save(fig, name: str) -> None:
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, f"{name}.pdf"))
    fig.savefig(os.path.join(FIGURES, f"{name}.png"))


def fig_lmoments() -> None:
    """L-moment ratio diagram of seasonal-naive residuals, one panel per dataset."""
    plt = _style()
    diag = pd.read_csv(DIAG)
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 3.9), sharex=True, sharey=True)
    for ax, d in zip(axes.ravel(), DATASETS, strict=True):
        sub = diag[(diag.dataset == d) & (diag.block == "bottom")]
        ax.scatter(sub.l_skew, sub.l_kurtosis, s=9, color=FAMILY_COLOR["Parametric"],
                   alpha=0.6, linewidths=0, label="bottom series")
        ax.axhline(NORMAL_L_KURTOSIS, color=INK_2, lw=1, ls="--")
        ax.plot([0], [NORMAL_L_KURTOSIS], marker="D", ms=5, color=INK,
                markeredgecolor="white", markeredgewidth=1, zorder=5)
        share = (sub.l_kurtosis > NORMAL_L_KURTOSIS).mean()
        ax.set_title(f"{DS_LABEL[d]}  ({100 * share:.0f}% above normal)", loc="left")
        ax.set_xlim(-0.45, 0.45)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"L-kurtosis $\tau_4$")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"L-skewness $\tau_3$")
    axes[0, 0].annotate("Gaussian", xy=(0, NORMAL_L_KURTOSIS), xytext=(0.12, 0.02),
                        fontsize=7, color=INK, arrowprops={"arrowstyle": "-",
                                                           "color": INK_2, "lw": 0.6})
    fig.tight_layout()
    _save(fig, "lmoments")
    plt.close(fig)


def fig_pit(pits: dict) -> None:
    plt = _style()
    heads = [h for h in ("gaussian", "dsf", "spline_copula")
             if any((d, h) in pits for d in DATASETS)]
    if not heads:
        return
    fig, axes = plt.subplots(len(heads), len(DATASETS), figsize=(6.8, 1.15 * len(heads) + 0.5),
                             sharex=True, sharey="row")
    axes = np.atleast_2d(axes)
    bins = np.linspace(0, 1, 11)
    colors = {"gaussian": INK_2, "dsf": FAMILY_COLOR["Learned, idiosyncratic"],
              "spline_copula": FAMILY_COLOR["Learned, copula"]}
    for i, h in enumerate(heads):
        for j, d in enumerate(DATASETS):
            ax = axes[i, j]
            arrays = pits.get((d, h), [])
            if arrays:
                allp = np.concatenate([a.ravel() for a in arrays])
                ax.hist(allp, bins=bins, density=True, color=colors[h],
                        edgecolor="white", linewidth=1)
            ax.axhline(1.0, color=INK, lw=0.8, ls="--")
            ax.set_ylim(0, 2.6)
            if i == 0:
                ax.set_title(DS_LABEL[d])
            if j == 0:
                ax.set_ylabel(PLAIN_LABEL[h])
            ax.set_xticks([0, 0.5, 1])
    fig.supxlabel("PIT of the bottom-level forecast", fontsize=8)
    fig.tight_layout()
    _save(fig, "pit")
    plt.close(fig)


def fig_delta(rolling: dict) -> None:
    """Rolling-origin Delta% vs Gaussian with bootstrap CIs, per dataset."""
    plt = _style()
    heads = HEADS[1:]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.8, 2.6), sharey=True)
    for ax, d in zip(axes, DATASETS, strict=True):
        for y, h in enumerate(heads):
            v = rolling.get((d, h))
            if not v:
                continue
            c = FAMILY_COLOR[FAMILY[h]]
            ax.plot([v["lo"], v["hi"]], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot(v["delta"], y, "o", ms=5, color=c, markeredgecolor="white",
                    markeredgewidth=1.2, zorder=3)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(DS_LABEL[d])
        ax.set_yticks(range(len(heads)))
        ax.set_yticklabels([PLAIN_LABEL[h] for h in heads])
        ax.invert_yaxis()
    fig.supxlabel(r"$\Delta$ sCRPS vs Gaussian CLOVER (%), rolling origins, 95% CI",
                  fontsize=8)
    handles = [plt.Line2D([], [], marker="o", color=c, lw=2, label=f)
               for f, c in FAMILY_COLOR.items()]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "delta")
    plt.close(fig)


def fig_factorial(fact: dict) -> None:
    plt = _style()
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.8, 1.9), sharey=False)
    colors = {"dsf": FAMILY_COLOR["Parametric"], "spline": FAMILY_COLOR["Learned, idiosyncratic"]}
    names = {"dsf": "DSF", "spline": "Spline"}
    for ax, d in zip(axes, DATASETS, strict=True):
        res = fact.get(d)
        if not res:
            continue
        for t in ("dsf", "spline"):
            ys = [res["cells"][f"{t}|idio"], res["cells"][f"{t}|copula"]]
            ax.plot([0, 1], ys, "-o", color=colors[t], lw=2, ms=5,
                    markeredgecolor="white", markeredgewidth=1.2)
            ax.annotate(names[t], (1, ys[1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["idio.", "copula"])
        ax.set_xlim(-0.25, 1.55)
        ax.set_title(DS_LABEL[d])
    axes[0].set_ylabel(r"$\Delta$ sCRPS (%)")
    fig.tight_layout()
    _save(fig, "factorial")
    plt.close(fig)


def fig_cd(ranks: dict, cd: float) -> None:
    """Critical-difference diagram (Demsar 2006)."""
    plt = _style()
    order = sorted(ranks, key=ranks.get)
    k = len(order)
    fig, ax = plt.subplots(figsize=(6.8, 1.9))
    ax.set_xlim(0.8, k + 0.2)
    ax.set_ylim(-1.6, 1.0)
    ax.axis("off")
    ax.plot([1, k], [0, 0], color=INK, lw=1)
    for r in range(1, k + 1):
        ax.plot([r, r], [0, 0.08], color=INK, lw=1)
        ax.text(r, 0.15, str(r), ha="center", va="bottom", fontsize=7)
    half = math.ceil(k / 2)
    for i, h in enumerate(order):
        r = ranks[h]
        left = i < half
        y = -0.35 - 0.22 * (i if left else k - 1 - i)
        xt = 0.9 if left else k + 0.1
        ax.plot([r, r, xt], [0, y, y], color=INK_2, lw=0.8)
        ax.text(xt + (-0.04 if left else 0.04), y,
                f"{PLAIN_LABEL[h]} ({r:.2f})", ha="right" if left else "left",
                va="center", fontsize=7)
    ax.plot([1, 1 + cd], [0.6, 0.6], color=INK, lw=1.5)
    ax.text(1 + cd / 2, 0.68, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7)
    # cliques: maximal groups whose rank range is within CD
    vals = [ranks[h] for h in order]
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] <= cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for n, (i, j) in enumerate(cliques):
        y = -0.12 - 0.07 * n
        ax.plot([vals[i] - 0.03, vals[j] + 0.03], [y, y], color=INK, lw=2.2,
                solid_capstyle="round")
    _save(fig, "cd")
    plt.close(fig)


# ------------------------------------------------------------------------- main
def main() -> int:
    os.makedirs(DATA, exist_ok=True)
    numbers: dict = {}
    table_datasets(numbers)
    table_nongauss(numbers)
    fig_lmoments()
    if not os.path.exists(RUNS):
        print("no runs yet; wrote the diagnostics only")
        return 0
    df = load_runs()
    numbers["n_runs"] = int(len(df))
    numbers["origins"] = {
        d: sorted(int(o) for o in df[df.dataset == d].origin_offset.unique())
        for d in DATASETS
    }
    table_official(df, numbers)
    rolling = table_rolling(df, numbers)
    ranks, chi2, p, cd, n = table_ranks(df, numbers)
    table_levels(df, numbers)
    table_tails_calibration(df, numbers)
    table_dependence(df, numbers)
    fact = factorial(df, numbers)
    table_mechanism(df, numbers)
    table_capacity(df, numbers)
    table_cost(df, numbers)
    pits = load_pits()
    model_pit_stats(pits, numbers)
    fig_pit(pits)
    fig_delta(rolling)
    fig_factorial(fact)
    fig_cd(ranks, cd)
    with open(os.path.join(DATA, "numbers.json"), "w", encoding="utf-8") as handle:
        json.dump(numbers, handle, indent=1, default=float)
    print(f"{len(df)} runs; Friedman chi2={chi2:.2f} p={p:.2g} over {n} blocks; "
          f"CD={cd:.2f}")
    print("average ranks:", {h: round(r, 2) for h, r in sorted(ranks.items(),
                                                               key=lambda x: x[1])})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
