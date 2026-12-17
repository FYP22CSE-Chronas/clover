"""Export results/point3_12seed/results.jsonl to a formatted multi-sheet .xlsx workbook.

Uses only Python's standard library (zipfile + xml) plus numpy/scipy so no extra
Excel packages are needed.

    python scripts/export_point3_excel.py
"""

from __future__ import annotations

import json
import os
import zipfile
from xml.sax.saxutils import escape

import numpy as np
from scipy.stats import wilcoxon

DATASETS = [
    "labour",
    "prison",
    "tourism_small",
    "traffic",
    "wiki2",
    "tourism_large",
    "police",
]
MODELS = ["gaussian", "dsf", "copula_spline", "pi_hsvp_dsf"]
N_SEEDS = 12


def _col_letter(idx: int) -> str:
    """1-based column index -> Excel column letter (1 -> A, 27 -> AA)."""
    out = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        out = chr(65 + rem) + out
    return out


def _wilcoxon_p(diffs: np.ndarray) -> float:
    if len(diffs) == 0 or np.allclose(diffs, 0.0):
        return 1.0
    return float(wilcoxon(diffs, alternative="two-sided", zero_method="wilcox").pvalue)


def _sheet_xml(rows: list[list[object]], col_widths: list[float]) -> str:
    """Build an OOXML worksheet with a bold shaded header row and frozen top row."""
    cols_xml = "".join(
        f'<col min="{i}" max="{i}" width="{w:.1f}" customWidth="1"/>'
        for i, w in enumerate(col_widths, start=1)
    )
    row_xmls: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        style = 1 if r_idx == 1 else 0
        cells: list[str] = []
        for c_idx, val in enumerate(row, start=1):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if val is None or val == "":
                cells.append(f'<c r="{ref}" s="{style}"/>')
            elif isinstance(val, (int, float, np.integer, np.floating)):
                fval = float(val)
                if np.isnan(fval) or np.isinf(fval):
                    cells.append(f'<c r="{ref}" s="{style}" t="inlineStr"><is><t/></is></c>')
                else:
                    cells.append(f'<c r="{ref}" s="{style}"><v>{val}</v></c>')
            else:
                text = escape(str(val))
                cells.append(
                    f'<c r="{ref}" s="{style}" t="inlineStr"><is><t>{text}</t></is></c>'
                )
        row_xmls.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        "</sheetView></sheetViews>"
        f"<cols>{cols_xml}</cols>"
        f'<sheetData>{"".join(row_xmls)}</sheetData>'
        "</worksheet>"
    )


def _write_xlsx(path: str, sheets: list[tuple[str, list[list[object]], list[float]]]) -> None:
    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    for i in range(1, len(sheets) + 1):
        content_types.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    content_types.append("</Types>")

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    wb_sheets = "".join(
        f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
        for i, (name, _, _) in enumerate(sheets, start=1)
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{wb_sheets}</sheets>"
        "</workbook>"
    )

    wb_rels_items = [
        f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(sheets) + 1)
    ]
    wb_rels_items.append(
        f'<Relationship Id="rId{len(sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(wb_rels_items)}'
        "</Relationships>"
    )

    # Style 0: default; Style 1: bold white text on dark slate fill (header row)
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<fonts count=\"2\">"
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>'
        "</fonts>"
        "<fills count=\"3\">"
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/><bgColor indexed="64"/></patternFill></fill>'
        "</fills>"
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", styles)
        for i, (_, rows, widths) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", _sheet_xml(rows, widths))


def main() -> int:
    jsonl_path = "results/point3_12seed/results.jsonl"
    out_path = "results/point3_12seed/point3_12seed_results.xlsx"

    records: list[dict] = []
    with open(jsonl_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    by_key = {(r["dataset"], r["model"], r["seed"]): r for r in records}

    # Sheet 1: Table 2.2 Summary
    summary_rows: list[list[object]] = [
        [
            "Dataset",
            "Model",
            "n",
            "Mean",
            "Std",
            "Mean ± Std",
            "Paired Diff (Model - Base)",
            "Rel Delta (%)",
            "Wins (/12)",
            "Wilcoxon p (two-sided)",
        ]
    ]
    for ds in DATASETS:
        base_vals = np.array(
            [by_key[(ds, "gaussian", s)]["scrps"]["Overall"] for s in range(N_SEEDS)],
            dtype=np.float64,
        )
        summary_rows.append(
            [
                ds,
                "gaussian (base)",
                N_SEEDS,
                round(float(base_vals.mean()), 6),
                round(float(base_vals.std(ddof=1)), 6),
                f"{base_vals.mean():.6f} ± {base_vals.std(ddof=1):.6f}",
                "",
                "",
                "",
                "",
            ]
        )
        for m in MODELS[1:]:
            m_vals = np.array(
                [by_key[(ds, m, s)]["scrps"]["Overall"] for s in range(N_SEEDS)],
                dtype=np.float64,
            )
            diffs = m_vals - base_vals
            rel = 100.0 * diffs.mean() / base_vals.mean()
            wins = int((m_vals < base_vals).sum())
            p_val = _wilcoxon_p(diffs)
            summary_rows.append(
                [
                    ds,
                    m,
                    N_SEEDS,
                    round(float(m_vals.mean()), 6),
                    round(float(m_vals.std(ddof=1)), 6),
                    f"{m_vals.mean():.6f} ± {m_vals.std(ddof=1):.6f}",
                    round(float(diffs.mean()), 6),
                    round(float(rel), 2),
                    f"{wins}/{N_SEEDS}",
                    round(float(p_val), 4),
                ]
            )
    summary_widths = [16, 18, 6, 12, 12, 24, 24, 14, 12, 22]

    # Sheet 2: Per-Seed Overall sCRPS (wide)
    seed_rows: list[list[object]] = [
        ["Dataset", "Model", *[f"Seed {s}" for s in range(N_SEEDS)], "Mean", "Std"]
    ]
    for ds in DATASETS:
        for m in MODELS:
            vals = [by_key[(ds, m, s)]["scrps"]["Overall"] for s in range(N_SEEDS)]
            arr = np.array(vals, dtype=np.float64)
            seed_rows.append(
                [
                    ds,
                    m,
                    *[round(float(v), 6) for v in vals],
                    round(float(arr.mean()), 6),
                    round(float(arr.std(ddof=1)), 6),
                ]
            )
    seed_widths = [16, 16, *([12] * N_SEEDS), 12, 12]

    # Sheet 3: Per-Seed All Runs (Long + Run Metadata)
    long_rows: list[list[object]] = [
        [
            "Dataset",
            "Model",
            "Seed",
            "Overall sCRPS",
            "Paired Diff vs Base",
            "Steps Run",
            "Best Step",
            "Best Val sCRPS",
            "Params",
            "Elapsed (s)",
        ]
    ]
    for ds in DATASETS:
        for s in range(N_SEEDS):
            base_score = by_key[(ds, "gaussian", s)]["scrps"]["Overall"]
            for m in MODELS:
                rec = by_key[(ds, m, s)]
                overall = rec["scrps"]["Overall"]
                diff = "" if m == "gaussian" else round(float(overall - base_score), 6)
                long_rows.append(
                    [
                        ds,
                        m,
                        s,
                        round(float(overall), 6),
                        diff,
                        rec["steps_run"],
                        rec["best_step"],
                        round(float(rec["best_val_scrps"]), 6),
                        rec["n_params"],
                        rec["elapsed_s"],
                    ]
                )
    long_widths = [16, 16, 8, 15, 20, 12, 12, 16, 12, 12]

    # Sheet 4: Per-Level sCRPS (every dataset x model x seed x level)
    level_rows: list[list[object]] = [["Dataset", "Model", "Seed", "Level", "sCRPS"]]
    for ds in DATASETS:
        for m in MODELS:
            for s in range(N_SEEDS):
                rec = by_key[(ds, m, s)]
                for lvl, val in rec["scrps"].items():
                    level_rows.append([ds, m, s, lvl, round(float(val), 6)])
    level_widths = [16, 16, 8, 36, 14]

    _write_xlsx(
        out_path,
        [
            ("Summary (Table 2.2)", summary_rows, summary_widths),
            ("Per-Seed Overall", seed_rows, seed_widths),
            ("All Runs (336)", long_rows, long_widths),
            ("Per-Level Detail", level_rows, level_widths),
        ],
    )
    print(f"Wrote {out_path}")
    print(
        f"  Sheets: Summary ({len(summary_rows) - 1} rows), "
        f"Per-Seed Overall ({len(seed_rows) - 1} rows), "
        f"All Runs ({len(long_rows) - 1} rows), "
        f"Per-Level Detail ({len(level_rows) - 1} rows)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
