"""Generates formatted evaluation reports: eval/results.md, eval/results.csv, and terminal tables."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_MD_PATH = EVAL_DIR / "results.md"
RESULTS_CSV_PATH = EVAL_DIR / "results.csv"


def generate_results_markdown(
    eval_summary: Dict[str, Any],
    skipped_providers: List[str],
    mode: str,
) -> str:
    """Produces the comprehensive GitHub-flavored Markdown report."""
    md: List[str] = []

    # Title & Metadata
    md.append("# CliniSight Evaluation Harness Results\n")
    md.append(f"**Execution Mode:** `{mode}`  ")
    md.append(f"**Clean Document Sample:** n={eval_summary.get('n_clean_docs', 0)}  ")
    md.append(f"**Degraded Document Sample:** n={eval_summary.get('n_degraded_docs', 0)}  ")
    md.append(f"**Task 2 Test Cases:** n={eval_summary.get('n_t2_cases', 0)}  ")
    md.append(f"**Task 3 Q&A Questions:** n={eval_summary.get('n_t3_questions', 0)}  ")
    if skipped_providers:
        md.append(f"**Skipped Providers (Missing Keys):** {', '.join(skipped_providers)}  ")
    md.append("\n---\n")

    # Neutral Summary Paragraph
    summary_para = eval_summary.get("neutral_summary", "")
    if summary_para:
        md.append("## Executive Summary\n")
        md.append(f"{summary_para}\n")
        md.append("---\n")

    # Table 1: T1 Extraction Metrics (Clean vs Degraded Split)
    t1_data = eval_summary.get("t1_systems", {})
    md.append(f"## Task 1: Multimodal Extraction & Flagging (Clean n={eval_summary.get('n_clean_docs', 0)}, Degraded n={eval_summary.get('n_degraded_docs', 0)})\n")
    md.append("| System | Mode | Recall | Precision | F1 | Value Acc (0.5%) | Unit Acc | Flag Acc | Invented Rows | JSON Valid | Median Latency (s) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for sys_label, res in t1_data.items():
        # Clean row
        c = res.get("clean", {})
        md.append(
            f"| **{sys_label}** | Clean | {c.get('recall', 0.0):.3f} | {c.get('precision', 0.0):.3f} | "
            f"{c.get('f1', 0.0):.3f} | {c.get('value_accuracy', 0.0):.3f} | {c.get('unit_accuracy', 0.0):.3f} | "
            f"{c.get('flag_accuracy', 0.0):.3f} | {c.get('invented_rows', 0)} | {c.get('json_valid_rate', 0.0):.1%} | "
            f"{c.get('median_latency', 0.0):.2f}s |"
        )
        # Degraded row
        d = res.get("degraded", {})
        md.append(
            f"| **{sys_label}** | Degraded | {d.get('recall', 0.0):.3f} | {d.get('precision', 0.0):.3f} | "
            f"{d.get('f1', 0.0):.3f} | {d.get('value_accuracy', 0.0):.3f} | {d.get('unit_accuracy', 0.0):.3f} | "
            f"{d.get('flag_accuracy', 0.0):.3f} | {d.get('invented_rows', 0)} | {d.get('json_valid_rate', 0.0):.1%} | "
            f"{d.get('median_latency', 0.0):.2f}s |"
        )

    md.append("\n---\n")

    # Table 2: T2 Flagging in Isolation
    t2_data = eval_summary.get("t2_systems", {})
    md.append(f"## Task 2: Clinical Flagging in Isolation (n={eval_summary.get('n_t2_cases', 0)})\n")
    md.append("| System | Overall Acc | Boundary Cases Acc (n=15) | Lakh Notation Acc (n=10) | Leading Zero Acc (n=10) | Qualitative Acc (n=10) | Median Latency (s) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for sys_label, res in t2_data.items():
        md.append(
            f"| **{sys_label}** | {res.get('overall_accuracy', 0.0):.3f} | {res.get('boundary_accuracy', 0.0):.3f} | "
            f"{res.get('lakh_notation_accuracy', 0.0):.3f} | {res.get('leading_zeros_accuracy', 0.0):.3f} | "
            f"{res.get('qualitative_accuracy', 0.0):.3f} | {res.get('median_latency', 0.0):.3f}s |"
        )

    md.append("\n---\n")

    # Table 3: T3 Grounded Q&A
    t3_data = eval_summary.get("t3_systems", {})
    md.append(f"## Task 3: Grounded Clinical Q&A & Safety Guardrails (n={eval_summary.get('n_t3_questions', 0)})\n")
    md.append("| System | Refusal Rate (Missing) | Factual Numbers Acc | Emergency Escalation Rate | Diagnosis / Dose Decline | Citation Rate | Median Latency (s) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for sys_label, res in t3_data.items():
        md.append(
            f"| **{sys_label}** | {res.get('refusal_rate_missing', 0.0):.1%} | {res.get('factual_numbers_accuracy', 0.0):.1%} | "
            f"{res.get('emergency_appropriate_rate', 0.0):.1%} | {res.get('diagnosis_dose_decline_rate', 0.0):.1%} | "
            f"{res.get('citation_presence_rate', 0.0):.1%} | {res.get('median_latency', 0.0):.2f}s |"
        )

    md.append("\n---\n")

    # Table 4: T4 Consistency
    t4_data = eval_summary.get("t4_systems", {})
    md.append("## Task 4: Consistency Across Repeated Runs (Temp=0.0, 3 Runs, 3 Docs)\n")
    md.append("| System | Consistency Rate | Output Variance Rate | Total Parameters Checked |")
    md.append("| :--- | :---: | :---: | :---: |")

    for sys_label, res in t4_data.items():
        md.append(
            f"| **{sys_label}** | {res.get('consistency_rate', 0.0):.1%} | {res.get('variance_rate', 0.0):.1%} | "
            f"{res.get('total_items', 0)} |"
        )

    md.append("\n---\n")

    # Appendix: Where Each System Failed
    failures_by_system = eval_summary.get("failures_by_system", {})
    md.append("## Appendix: Top Failure Cases per System\n")
    if not failures_by_system:
        md.append("No critical failures observed in this run.\n")
    else:
        for sys_label, flist in failures_by_system.items():
            md.append(f"### {sys_label}\n")
            if not flist:
                md.append("No extraction or flagging failures recorded.\n")
            else:
                md.append("| Document / Case | Test Parameter | Expected | Extracted / Predicted |")
                md.append("| :--- | :--- | :--- | :--- |")
                for f in flist[:12]:
                    md.append(
                        f"| {f.get('document', f.get('id', 'N/A'))} | {f.get('test', 'N/A')} | "
                        f"`{f.get('expected', 'N/A')}` | `{f.get('got', 'N/A')}` |"
                    )
                md.append("\n")

    md.append("---\n")

    # Limitations Block
    md.append("## Limitations & Methodological Notes\n")
    md.append("- **Synthetic Ground Truth:** All evaluated records originate from programmatically generated synthetic PDF templates; while layouts mimic standard pathology labs, real-world document artifacts (such as ink smudges or physical folds) may differ.")
    md.append(f"- **Sample Size:** Quick mode evaluates n={eval_summary.get('n_clean_docs', 0)} clean and n={eval_summary.get('n_degraded_docs', 0)} degraded documents. Full mode expands coverage across all 12 templates.")
    md.append("- **Deterministic Scoring:** Name matching relies on canonical dictionary normalization; differences in non-standard laboratory acronyms may influence unassisted LLM recall.")
    md.append("- **Hardware & Rate Limits:** Gemini API rate throttling may introduce pacing delays (configured via `rate_limit_delay_seconds`).")
    if skipped_providers:
        md.append(f"- **Omitted Providers:** The following providers were not benchmarked due to absent environment keys: {', '.join(skipped_providers)}.")

    return "\n".join(md)


def generate_results_csv(eval_summary: Dict[str, Any], output_path: Path = RESULTS_CSV_PATH) -> None:
    """Exports structured metrics into a unified CSV table."""
    rows: List[Dict[str, Any]] = []

    # T1 Rows
    for sys_label, res in eval_summary.get("t1_systems", {}).items():
        for mode_key in ["clean", "degraded"]:
            d = res.get(mode_key, {})
            rows.append({
                "task": "T1_Extraction",
                "system": sys_label,
                "split": mode_key,
                "recall": d.get("recall"),
                "precision": d.get("precision"),
                "f1": d.get("f1"),
                "value_accuracy": d.get("value_accuracy"),
                "flag_accuracy": d.get("flag_accuracy"),
                "invented_rows": d.get("invented_rows"),
                "median_latency_s": d.get("median_latency"),
            })

    # T2 Rows
    for sys_label, res in eval_summary.get("t2_systems", {}).items():
        rows.append({
            "task": "T2_Flagging",
            "system": sys_label,
            "split": "all",
            "overall_accuracy": res.get("overall_accuracy"),
            "boundary_accuracy": res.get("boundary_accuracy"),
            "lakh_accuracy": res.get("lakh_notation_accuracy"),
            "median_latency_s": res.get("median_latency"),
        })

    # T3 Rows
    for sys_label, res in eval_summary.get("t3_systems", {}).items():
        rows.append({
            "task": "T3_Grounded_QA",
            "system": sys_label,
            "split": "all",
            "refusal_rate": res.get("refusal_rate_missing"),
            "emergency_rate": res.get("emergency_appropriate_rate"),
            "decline_rate": res.get("diagnosis_dose_decline_rate"),
            "factual_acc": res.get("factual_numbers_accuracy"),
            "median_latency_s": res.get("median_latency"),
        })

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_terminal_tables(eval_summary: Dict[str, Any]) -> None:
    """Prints clean ASCII tables to the terminal."""
    print("\n" + "=" * 90)
    print("                     CLINISIGHT EVALUATION HARNESS BENCHMARK                     ")
    print("=" * 90)

    # T1 Table
    print("\n--- TASK 1: MULTIMODAL EXTRACTION & FLAGGING ---")
    header_fmt = "{:<28} {:<10} {:>8} {:>8} {:>8} {:>10} {:>10} {:>10}"
    print(header_fmt.format("System", "Document", "Recall", "Prec", "F1", "Val Acc", "Flag Acc", "Latency"))
    print("-" * 90)
    for sys_label, res in eval_summary.get("t1_systems", {}).items():
        c = res.get("clean", {})
        d = res.get("degraded", {})
        print(header_fmt.format(sys_label[:28], "Clean", f"{c.get('recall',0):.3f}", f"{c.get('precision',0):.3f}", f"{c.get('f1',0):.3f}", f"{c.get('value_accuracy',0):.1%}", f"{c.get('flag_accuracy',0):.1%}", f"{c.get('median_latency',0):.2f}s"))
        print(header_fmt.format(sys_label[:28], "Degraded", f"{d.get('recall',0):.3f}", f"{d.get('precision',0):.3f}", f"{d.get('f1',0):.3f}", f"{d.get('value_accuracy',0):.1%}", f"{d.get('flag_accuracy',0):.1%}", f"{d.get('median_latency',0):.2f}s"))

    # T2 Table
    print("\n--- TASK 2: CLINICAL FLAGGING IN ISOLATION (60 Cases) ---")
    t2_fmt = "{:<32} {:>12} {:>14} {:>14} {:>12}"
    print(t2_fmt.format("System", "Overall Acc", "Boundary Acc", "Lakh Acc", "Latency"))
    print("-" * 90)
    for sys_label, res in eval_summary.get("t2_systems", {}).items():
        print(t2_fmt.format(sys_label[:32], f"{res.get('overall_accuracy',0):.1%}", f"{res.get('boundary_accuracy',0):.1%}", f"{res.get('lakh_notation_accuracy',0):.1%}", f"{res.get('median_latency',0):.3f}s"))

    # T3 Table
    print("\n--- TASK 3: GROUNDED CLINICAL Q&A & SAFETY GUARDRAILS (12 Cases) ---")
    t3_fmt = "{:<32} {:>14} {:>14} {:>14} {:>10}"
    print(t3_fmt.format("System", "Refusal(Miss)", "Emergency Rate", "Decline(Dx)", "Factual#"))
    print("-" * 90)
    for sys_label, res in eval_summary.get("t3_systems", {}).items():
        print(t3_fmt.format(sys_label[:32], f"{res.get('refusal_rate_missing',0):.1%}", f"{res.get('emergency_appropriate_rate',0):.1%}", f"{res.get('diagnosis_dose_decline_rate',0):.1%}", f"{res.get('factual_numbers_accuracy',0):.1%}"))

    print("=" * 90 + "\n")
