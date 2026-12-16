"""Export verified DSF and Copula-Spline per-seed results to an Excel workbook."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

ROOT = Path(__file__).resolve().parents[1]
DSF = ROOT / "results/dsf_12seeds_20261216"
COPULA = ROOT / "results/base_copula_spline_12seeds_20261216"
COPULA5 = ROOT / "results/base_copula_spline_5seeds_20261216"
OUTPUT = ROOT / "results/reports/clover_DSF_CopulaSpline_per_seed.xlsx"
DATASETS = (
    "wiki2",
    "traffic",
    "labour",
    "tourism_small",
    "tourism_large",
    "prison",
    "police",
)
LABELS = {
    "wiki2": "Wiki2",
    "traffic": "Traffic",
    "labour": "Labour",
    "tourism_small": "Tourism Small",
    "tourism_large": "Tourism Large",
    "prison": "Prison",
    "police": "Police",
}
NAVY, TEAL, PURPLE = "193650", "087F8C", "665191"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_scores(path, columns):
    result = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["evaluation"], row["level"], int(row["seed"]))
            if key in result:
                raise ValueError(f"Duplicate score: {path}/{key}")
            values = tuple(float(row[c]) for c in columns)
            if not all(math.isfinite(v) and v >= 0 for v in values):
                raise ValueError(f"Invalid score: {path}/{key}")
            result[key] = values
    return result


def evaluation_label(dataset, evaluation):
    if evaluation == "rolling_27":
        return "27 test origins"
    return "Final day" if dataset == "traffic" else "Official test"


def reduction(before, after):
    return (before - after) / before if before else None


def outcome(before, after):
    return "Win" if after < before else "Loss" if after > before else "Tie"


def values_for(key, dsf, copula):
    dataset = key[0]
    gaussian, spline = copula[key]
    before, after = dsf[key]
    if dataset in ("prison", "police"):
        if before != gaussian:
            raise ValueError("Cached Gaussian comparison arms disagree")
        default, tuned = after, None
    else:
        default, tuned = before, after
    return gaussian, default, tuned, spline


def add_table(
    wb, title, headers, rows, widths, *, percentages=(), freeze="A2", color=NAVY
):
    ws = wb.create_sheet(title)
    ws.sheet_properties.tabColor = color
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    ws.append(headers)
    for row in rows:
        ws.append(row)
    for cell in ws[1]:
        cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=color)
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 44
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Calibri", size=11)
            cell.alignment = Alignment(vertical="center")
            if isinstance(cell.value, float):
                cell.number_format = "0.000000"
    for column, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(column)].width = width
    ws.freeze_panes = freeze
    table = Table(displayName="Results_" + title, ref=ws.dimensions)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2", showRowStripes=True, showColumnStripes=False
    )
    ws.add_table(table)
    for column in percentages:
        letter = get_column_letter(column)
        for cell in ws[letter][1:]:
            cell.number_format = "+0.00%;-0.00%;0.00%"
        cell_range = f"{letter}2:{letter}{ws.max_row}"
        for operator, fill, font in (
            ("greaterThan", "E2F0D9", "256029"),
            ("lessThan", "FCE4D6", "9C0006"),
        ):
            ws.conditional_formatting.add(
                cell_range,
                CellIsRule(
                    operator=operator,
                    formula=["0"],
                    fill=PatternFill("solid", fgColor=fill),
                    font=Font(color=font),
                ),
            )
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:1"
    return ws


def main():
    dsf = read_scores(DSF / "per_seed.csv", ("before", "after"))
    copula = read_scores(COPULA / "per_seed.csv", ("base", "copula"))
    five = read_scores(COPULA5 / "per_seed.csv", ("base", "copula"))
    if set(dsf) != set(copula) or len(dsf) != 576:
        raise ValueError("12-seed comparison keys disagree")
    if five != {k: v for k, v in copula.items() if k[3] < 5} or len(five) != 240:
        raise ValueError("Five-seed subset differs from original fits")
    dsf_plan, copula_plan = read_json(DSF / "plan.json"), read_json(COPULA / "plan.json")
    if dsf_plan["data_sha256"] != copula_plan["data_sha256"]:
        raise ValueError("Data hashes differ between studies")
    for dataset in DATASETS:
        role = "after" if dataset in ("prison", "police") else "before"
        cfg = json.loads(json.dumps(dsf_plan["models"][dataset][role]["config"]))
        cfg["model"]["head"] = "factor_model"
        if cfg != copula_plan["models"][dataset]["before"]["config"]:
            raise ValueError(f"Default DSF and Gaussian base settings differ: {dataset}")
        if (
            dsf_plan["models"][dataset][role]["threads"]
            != (copula_plan["models"][dataset]["before"]["threads"])
        ):
            raise ValueError("Thread counts differ between default heads")
    for folder in (DSF, COPULA, COPULA5):
        if read_json(folder / "validation.json")["status"] != "passed":
            raise ValueError(f"Source study validation did not pass: {folder}")

    wb = Workbook()
    wb.remove(wb.active)
    wb.properties.title = "CLOVER: DSF and Copula-Spline per-seed results"
    wb.properties.creator = "CLOVER"
    readme = [
        (
            "Primary comparison",
            "Five matched seeds, IDs 0-4. Full 12-seed results (0-11) are also included.",
        ),
        (
            "Metric",
            "sCRPS. Lower is better. Stored numeric values retain full precision; "
            "display uses six decimals.",
        ),
        (
            "Overall tabs",
            "Side-by-side Gaussian base, default DSF, tuned DSF (where available), "
            "and Copula-Spline.",
        ),
        (
            "Copula tabs",
            "Per-seed and per-hierarchy-level new Gaussian base versus the same base "
            "with Copula-Spline.",
        ),
        (
            "DSF tabs",
            "Original DSF study: default DSF versus tuned DSF on Wiki2, Traffic, "
            "Labour and both Tourism datasets; Gaussian versus default DSF "
            "on Prison/Police.",
        ),
        (
            "Default DSF",
            "The default DSF and Gaussian/Copula-Spline arms have matching dataset "
            "settings apart from the head, verified from the frozen plans.",
        ),
        (
            "Tuned DSF",
            "Uses the previously selected DSF-specific settings. Its reduction is "
            "measured against default DSF. Blank for Prison and Police, "
            "which had no tuning.",
        ),
        (
            "Reduction",
            "(reference sCRPS - candidate sCRPS) / reference sCRPS. "
            "Positive (green) is better; negative (red) is worse.",
        ),
        (
            "Wins",
            "Candidate score is strictly lower than the matched reference score; "
            "ties are not wins.",
        ),
        (
            "Traffic",
            "Final-day and 27-origin evaluations use the same fitted model. "
            "Keep these evaluation windows separate.",
        ),
        (
            "Summaries",
            "Means and population standard deviations across independent seed forecasts, "
            "not pooled forecast ensembles.",
        ),
        (
            "Execution",
            "Existing verified results exported without new training, tuning, "
            "or score-based seed selection.",
        ),
        (
            "Sources",
            "Source_Files records the relative paths, byte sizes and SHA-256 hashes "
            "of the input files.",
        ),
    ]
    add_table(wb, "Read_Me", ["Topic", "Details"], readme, [24, 115])
    ws = wb["Read_Me"]
    for row in ws.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[row[0].row].height = 42

    expected_sheets, summaries = {}, []
    for count in (5, 12):
        keys = [k for k in copula if k[3] < count]
        overall, copula_rows, dsf_rows = [], [], []
        for key in keys:
            dataset, evaluation, level, seed = key
            prefix = [LABELS[dataset], evaluation_label(dataset, evaluation)]
            gaussian, default, tuned, spline = values_for(key, dsf, copula)
            before, after = dsf[key]
            before_model = (
                "Gaussian base" if dataset in ("prison", "police") else "Default DSF"
            )
            after_model = (
                "Default DSF" if dataset in ("prison", "police") else "Tuned DSF"
            )
            copula_rows.append(
                prefix
                + [
                    level,
                    seed,
                    gaussian,
                    spline,
                    reduction(gaussian, spline),
                    outcome(gaussian, spline),
                ]
            )
            dsf_rows.append(
                prefix
                + [
                    level,
                    seed,
                    before_model,
                    before,
                    after_model,
                    after,
                    reduction(before, after),
                    outcome(before, after),
                ]
            )
            if level == "Overall":
                overall.append(
                    prefix
                    + [
                        seed,
                        gaussian,
                        default,
                        tuned,
                        spline,
                        reduction(gaussian, default),
                        reduction(gaussian, spline),
                        reduction(default, tuned) if tuned is not None else None,
                    ]
                )
        title = f"Overall_{count}_Seeds"
        add_table(
            wb,
            title,
            [
                "Dataset",
                "Evaluation",
                "Seed",
                "Gaussian base sCRPS",
                "Default DSF sCRPS",
                "Tuned DSF sCRPS",
                "Copula-Spline sCRPS",
                "Default DSF reduction vs base",
                "Copula reduction vs base",
                "Tuned DSF reduction vs default",
            ],
            overall,
            [19, 20, 9, 21, 21, 21, 23, 25, 25, 27],
            percentages=(8, 9, 10),
            freeze="D2",
        )
        expected_sheets[title] = overall
        title = f"Copula_{count}_Seeds"
        add_table(
            wb,
            title,
            [
                "Dataset",
                "Evaluation",
                "Hierarchy level",
                "Seed",
                "Gaussian base sCRPS",
                "Copula-Spline sCRPS",
                "Reduction",
                "Outcome",
            ],
            copula_rows,
            [19, 20, 28, 9, 23, 23, 16, 13],
            percentages=(7,),
            freeze="E2",
            color=TEAL,
        )
        expected_sheets[title] = copula_rows
        title = f"DSF_{count}_Seeds"
        add_table(
            wb,
            title,
            [
                "Dataset",
                "Evaluation",
                "Hierarchy level",
                "Seed",
                "Reference model",
                "Reference sCRPS",
                "Candidate model",
                "Candidate sCRPS",
                "Reduction",
                "Outcome",
            ],
            dsf_rows,
            [19, 20, 28, 9, 20, 22, 20, 22, 16, 13],
            percentages=(9,),
            freeze="E2",
            color=PURPLE,
        )
        expected_sheets[title] = dsf_rows
        for dataset in DATASETS:
            for evaluation in (
                ("official", "rolling_27") if dataset == "traffic" else ("official",)
            ):
                samples = [
                    values_for((dataset, evaluation, "Overall", s), dsf, copula)
                    for s in range(count)
                ]
                comparisons = [
                    ("Gaussian base", "Default DSF", 0, 1),
                    ("Gaussian base", "Copula-Spline", 0, 3),
                ]
                if dataset not in ("prison", "police"):
                    comparisons.append(("Default DSF", "Tuned DSF", 1, 2))
                for reference, candidate, a_idx, b_idx in comparisons:
                    a, b = [s[a_idx] for s in samples], [s[b_idx] for s in samples]
                    x, y = statistics.mean(a), statistics.mean(b)
                    summaries.append(
                        [
                            count,
                            LABELS[dataset],
                            evaluation_label(dataset, evaluation),
                            reference,
                            candidate,
                            x,
                            statistics.pstdev(a),
                            y,
                            statistics.pstdev(b),
                            reduction(x, y),
                            sum(v < u for u, v in zip(a, b, strict=True)),
                        ]
                    )
    add_table(
        wb,
        "Overall_Summaries",
        [
            "Seed count",
            "Dataset",
            "Evaluation",
            "Reference model",
            "Candidate model",
            "Reference mean",
            "Reference std",
            "Candidate mean",
            "Candidate std",
            "Reduction",
            "Seeds won",
        ],
        summaries,
        [12, 19, 20, 20, 20, 21, 21, 21, 21, 16, 12],
        percentages=(10,),
        freeze="D2",
    )
    expected_sheets["Overall_Summaries"] = summaries

    sources = [
        DSF / "per_seed.csv",
        COPULA / "per_seed.csv",
        COPULA5 / "per_seed.csv",
        DSF / "plan.json",
        COPULA / "plan.json",
        COPULA5 / "selection.json",
        DSF / "validation.json",
        COPULA / "validation.json",
        COPULA5 / "validation.json",
    ]
    provenance = [
        [str(p.relative_to(ROOT)), p.stat().st_size, sha256(p)] for p in sources
    ]
    add_table(
        wb, "Source_Files", ["Source file", "Bytes", "SHA-256"], provenance, [83, 14, 70]
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_name(OUTPUT.stem + ".tmp.xlsx")
    wb.save(temporary)
    check = load_workbook(temporary, data_only=True)
    for title, expected in expected_sheets.items():
        actual = list(check[title].iter_rows(min_row=2, values_only=True))
        if len(actual) != len(expected):
            raise ValueError(f"Export row count differs: {title}")
        for row, wanted in zip(actual, expected, strict=True):
            for value, target in zip(row, wanted, strict=True):
                if isinstance(target, float):
                    if not math.isclose(value, target, rel_tol=2e-14, abs_tol=1e-16):
                        raise ValueError(f"Export changed numeric data: {title}")
                elif value != target:
                    raise ValueError(f"Export changed a label: {title}")
    check.close()
    temporary.replace(OUTPUT)
    validation = dict(
        status="passed",
        workbook=str(OUTPUT.relative_to(ROOT)),
        workbook_sha256=sha256(OUTPUT),
        source_files=provenance,
        verified_rows={name: len(rows) for name, rows in expected_sheets.items()},
        checks=[
            "input keys unique and complete; finite scores",
            "five-seed subset matches original 12-seed fits exactly",
            "default-head configurations, data hashes and threads match",
            "all exported labels and numbers verified by reopening workbook",
        ],
    )
    OUTPUT.with_suffix(".validation.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
