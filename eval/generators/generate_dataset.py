"""Synthetic dataset generator for CliniSight evaluation harness.

Generates 12 fictional lab report PDFs and corresponding JSON answer keys.
Includes 8 clean documents and 4 degraded phone-photo simulated documents.
All patient names, doctor names, and lab names are strictly synthetic.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

EVAL_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def check_data_guard(file_path: Path) -> None:
    """Enforce strict guard that files being accessed or evaluated are in eval/data."""
    resolved = file_path.resolve()
    data_dir = EVAL_DATA_DIR.resolve()
    try:
        resolved.relative_to(data_dir)
    except ValueError:
        raise PermissionError(
            f"SAFETY GUARD: Operation refused on '{resolved}' outside {data_dir}"
        )
    if resolved.name.lower() in {"report.pdf"}:
        raise PermissionError(
            f"SAFETY GUARD: Forbidden document name '{resolved.name}' detected."
        )


# Definition of 8 base clinical document profiles (clean)
DOC_SPECS = [
    {
        "id": "doc_01_cbc_clean",
        "title": "Complete Blood Count (CBC) Panel",
        "patient": {"name": "Aarav Sharma", "age": 28, "gender": "Male", "date": "2026-02-14"},
        "lab": "MetroHealth Diagnostic Center",
        "doc": "Dr. Sanjay Deshmukh",
        "font": "Helvetica",
        "tests": [
            {"test_name": "Hemoglobin", "canonical_name": "Hemoglobin", "value": 13.8, "value_type": "numeric", "unit": "g/dL", "reference_low": 13.0, "reference_high": 17.0, "reference_text": "13.0 - 17.0", "correct_flag": "normal"},
            {"test_name": "Total RBC Count", "canonical_name": "Total RBC Count", "value": 4.95, "value_type": "numeric", "unit": "mill/cmm", "reference_low": 4.5, "reference_high": 5.9, "reference_text": "4.5 - 5.9", "correct_flag": "normal"},
            {"test_name": "Packed Cell Volume (PCV)", "canonical_name": "Packed Cell Volume", "value": 42.1, "value_type": "numeric", "unit": "%", "reference_low": 40.0, "reference_high": 50.0, "reference_text": "40.0 - 50.0", "correct_flag": "normal"},
            {"test_name": "Mean Corpuscular Volume (MCV)", "canonical_name": "Mean Corpuscular Volume", "value": 85.0, "value_type": "numeric", "unit": "fL", "reference_low": 80.0, "reference_high": 100.0, "reference_text": "80.0 - 100.0", "correct_flag": "normal"},
            {"test_name": "Mean Corpuscular Hemoglobin (MCH)", "canonical_name": "MCH", "value": 27.9, "value_type": "numeric", "unit": "pg", "reference_low": 27.0, "reference_high": 33.0, "reference_text": "27.0 - 33.0", "correct_flag": "normal"},
            {"test_name": "MCHC", "canonical_name": "MCHC", "value": 32.8, "value_type": "numeric", "unit": "%", "reference_low": 32.0, "reference_high": 36.0, "reference_text": "32.0 - 36.0", "correct_flag": "normal"},
            {"test_name": "RDW", "canonical_name": "RDW", "value": 12.8, "value_type": "numeric", "unit": "%", "reference_low": 11.5, "reference_high": 14.5, "reference_text": "11.5 - 14.5", "correct_flag": "normal"},
            {"test_name": "Total WBC Count", "canonical_name": "Total WBC Count", "value": 7400, "value_type": "numeric", "unit": "/cmm", "reference_low": 4000, "reference_high": 11000, "reference_text": "4000 - 11000", "correct_flag": "normal"},
            {"test_name": "Neutrophils", "canonical_name": "Neutrophils", "value": 64, "value_type": "numeric", "unit": "%", "reference_low": 40, "reference_high": 75, "reference_text": "40 - 75", "correct_flag": "normal"},
            {"test_name": "Lymphocytes", "canonical_name": "Lymphocytes", "value": 28, "value_type": "numeric", "unit": "%", "reference_low": 20, "reference_high": 45, "reference_text": "20 - 45", "correct_flag": "normal"},
            {"test_name": "Eosinophils", "canonical_name": "Eosinophils", "value": 4, "value_type": "numeric", "unit": "%", "reference_low": 1, "reference_high": 6, "reference_text": "1 - 6", "correct_flag": "normal"},
            {"test_name": "Monocytes", "canonical_name": "Monocytes", "value": 3, "value_type": "numeric", "unit": "%", "reference_low": 2, "reference_high": 8, "reference_text": "2 - 8", "correct_flag": "normal"},
            {"test_name": "Basophils", "canonical_name": "Basophils", "value": 1, "value_type": "numeric", "unit": "%", "reference_low": 0, "reference_high": 1, "reference_text": "0 - 1", "correct_flag": "normal"},
            {"test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "2.40 Lac", "value_type": "lakh", "unit": "Lac/c.mm", "reference_low": 1.5, "reference_high": 4.5, "reference_text": "1.50 - 4.50 Lac", "correct_flag": "normal"},
        ],
    },
    {
        "id": "doc_02_lipid_clean",
        "title": "Comprehensive Lipid & Cardiovascular Risk Panel",
        "patient": {"name": "Priya Patel", "age": 52, "gender": "Female", "date": "2026-03-01"},
        "lab": "Apex Clinical Diagnostic Laboratories",
        "doc": "Dr. Meera Nambiar",
        "font": "Helvetica",
        "tests": [
            {"test_name": "Total Cholesterol", "canonical_name": "Total Cholesterol", "value": 248.0, "value_type": "numeric", "unit": "mg/dL", "reference_low": None, "reference_high": 200.0, "reference_text": "< 200.0 Desirable; 200-239 Borderline; >= 240 High", "correct_flag": "high"},
            {"test_name": "HDL Cholesterol", "canonical_name": "HDL Cholesterol", "value": 36.5, "value_type": "numeric", "unit": "mg/dL", "reference_low": 40.0, "reference_high": None, "reference_text": "> 40.0 Normal", "correct_flag": "low"},
            {"test_name": "LDL Cholesterol", "canonical_name": "LDL Cholesterol", "value": 162.0, "value_type": "numeric", "unit": "mg/dL", "reference_low": None, "reference_high": 100.0, "reference_text": "< 100.0 Optimal; 100-129 Near Optimal; 130-159 Borderline; >= 160 High", "correct_flag": "high"},
            {"test_name": "Triglycerides", "canonical_name": "Triglycerides", "value": 195.0, "value_type": "numeric", "unit": "mg/dL", "reference_low": None, "reference_high": 150.0, "reference_text": "< 150.0 Normal; 150-199 Borderline High; >= 200 High", "correct_flag": "high"},
            {"test_name": "VLDL Cholesterol", "canonical_name": "VLDL Cholesterol", "value": 39.0, "value_type": "numeric", "unit": "mg/dL", "reference_low": 5.0, "reference_high": 40.0, "reference_text": "5.0 - 40.0", "correct_flag": "normal"},
            {"test_name": "Total Cholesterol / HDL Ratio", "canonical_name": "TC / HDL Ratio", "value": 6.79, "value_type": "numeric", "unit": "ratio", "reference_low": None, "reference_high": 4.5, "reference_text": "< 4.5 Desirable", "correct_flag": "high"},
        ],
    },
    {
        "id": "doc_03_thyroid_clean",
        "title": "Thyroid Hormone Profile",
        "patient": {"name": "Vikram Malhotra", "age": 41, "gender": "Male", "date": "2026-03-10"},
        "lab": "Zenith Pathology & Endocrine Care",
        "doc": "Dr. Arvind Swaminathan",
        "font": "Times-Roman",
        "tests": [
            {"test_name": "Thyroid Stimulating Hormone (TSH)", "canonical_name": "TSH", "value": 8.45, "value_type": "numeric", "unit": "uIU/mL", "reference_low": 0.35, "reference_high": 4.94, "reference_text": "0.35 - 4.94", "correct_flag": "high"},
            {"test_name": "Total Triiodothyronine (T3)", "canonical_name": "Total T3", "value": 1.15, "value_type": "numeric", "unit": "ng/mL", "reference_low": 0.80, "reference_high": 2.00, "reference_text": "0.80 - 2.00", "correct_flag": "normal"},
            {"test_name": "Total Thyroxine (T4)", "canonical_name": "Total T4", "value": 8.20, "value_type": "numeric", "unit": "ug/dL", "reference_low": 5.10, "reference_high": 14.10, "reference_text": "5.10 - 14.10", "correct_flag": "normal"},
            {"test_name": "Free Triiodothyronine (FT3)", "canonical_name": "Free T3", "value": 2.95, "value_type": "numeric", "unit": "pg/mL", "reference_low": 2.30, "reference_high": 4.20, "reference_text": "2.30 - 4.20", "correct_flag": "normal"},
            {"test_name": "Free Thyroxine (FT4)", "canonical_name": "Free T4", "value": 1.05, "value_type": "numeric", "unit": "ng/dL", "reference_low": 0.93, "reference_high": 1.70, "reference_text": "0.93 - 1.70", "correct_flag": "normal"},
        ],
    },
    {
        "id": "doc_04_diabetic_clean",
        "title": "Glycemic & Metabolic Profile",
        "patient": {"name": "Ananya Iyer", "age": 46, "gender": "Female", "date": "2026-03-15"},
        "lab": "PrimeCare PathLabs",
        "doc": "Dr. Shalini Kulkarni",
        "font": "Helvetica",
        "tests": [
            {"test_name": "Fasting Blood Sugar (Glucose)", "canonical_name": "Fasting Blood Sugar", "value": 138.0, "value_type": "numeric", "unit": "mg/dL", "reference_low": 70.0, "reference_high": 100.0, "reference_text": "70.0 - 100.0 Normal; 100-125 Impaired; >= 126 Diabetic", "correct_flag": "high"},
            {"test_name": "Post Prandial Blood Sugar", "canonical_name": "Post Prandial Blood Sugar", "value": 208.0, "value_type": "numeric", "unit": "mg/dL", "reference_low": None, "reference_high": 140.0, "reference_text": "< 140.0 Normal; 140-199 Pre-diabetic; >= 200 Diabetic", "correct_flag": "high"},
            {"test_name": "HbA1c (Glycosylated Hemoglobin)", "canonical_name": "HbA1c", "value": 8.1, "value_type": "numeric", "unit": "%", "reference_low": 4.0, "reference_high": 5.6, "reference_text": "4.0 - 5.6 Normal; 5.7 - 6.4 Pre-diabetic; >= 6.5 Diabetic", "correct_flag": "high"},
            {"test_name": "Estimated Average Glucose (eAG)", "canonical_name": "Estimated Average Glucose", "value": 186.0, "value_type": "numeric", "unit": "mg/dL", "reference_low": None, "reference_high": 126.0, "reference_text": "< 126.0 Normal", "correct_flag": "high"},
            {"test_name": "Urine Glucose (Qualitative)", "canonical_name": "Urine Sugar", "value": "Positive", "value_type": "qualitative", "unit": None, "reference_low": None, "reference_high": None, "reference_text": "Negative", "correct_flag": "high"},
        ],
    },
    {
        "id": "doc_05_renal_clean",
        "title": "Renal Function & Electrolyte Profile",
        "patient": {"name": "Rohan Verma", "age": 60, "gender": "Male", "date": "2026-03-20"},
        "lab": "Beacon Clinical Diagnostics",
        "doc": "Dr. Sanjay Deshmukh",
        "font": "Helvetica",
        "tests": [
            {"test_name": "Serum Creatinine", "canonical_name": "Serum Creatinine", "value": 1.95, "value_type": "numeric", "unit": "mg/dL", "reference_low": 0.60, "reference_high": 1.30, "reference_text": "0.60 - 1.30", "correct_flag": "high"},
            {"test_name": "Blood Urea", "canonical_name": "Blood Urea", "value": 48.0, "value_type": "numeric", "unit": "mg/dL", "reference_low": 15.0, "reference_high": 40.0, "reference_text": "15.0 - 40.0", "correct_flag": "high"},
            {"test_name": "Blood Urea Nitrogen (BUN)", "canonical_name": "BUN", "value": 22.4, "value_type": "numeric", "unit": "mg/dL", "reference_low": 7.0, "reference_high": 20.0, "reference_text": "7.0 - 20.0", "correct_flag": "high"},
            {"test_name": "Serum Uric Acid", "canonical_name": "Serum Uric Acid", "value": 7.8, "value_type": "numeric", "unit": "mg/dL", "reference_low": 3.5, "reference_high": 7.2, "reference_text": "3.5 - 7.2", "correct_flag": "high"},
            {"test_name": "Serum Sodium (Na)", "canonical_name": "Serum Sodium", "value": 139.0, "value_type": "numeric", "unit": "mEq/L", "reference_low": 135.0, "reference_high": 145.0, "reference_text": "135.0 - 145.0", "correct_flag": "normal"},
            {"test_name": "Serum Potassium (K)", "canonical_name": "Serum Potassium", "value": 5.7, "value_type": "numeric", "unit": "mEq/L", "reference_low": 3.5, "reference_high": 5.1, "reference_text": "3.5 - 5.1", "correct_flag": "high"},
            {"test_name": "Serum Chloride (Cl)", "canonical_name": "Serum Chloride", "value": 101.0, "value_type": "numeric", "unit": "mEq/L", "reference_low": 98.0, "reference_high": 107.0, "reference_text": "98.0 - 107.0", "correct_flag": "normal"},
        ],
    },
    {
        "id": "doc_06_qualitative_clean",
        "title": "Serology & Infectious Screening",
        "patient": {"name": "Sneha Rao", "age": 29, "gender": "Female", "date": "2026-03-25"},
        "lab": "Pulse Healthcare Diagnostic Lab",
        "doc": "Dr. Meera Nambiar",
        "font": "Helvetica",
        "tests": [
            {"test_name": "Urine Pregnancy Test (hCG)", "canonical_name": "Urine Pregnancy Test", "value": "Negative", "value_type": "qualitative", "unit": None, "reference_low": None, "reference_high": None, "reference_text": "Negative", "correct_flag": "normal"},
            {"test_name": "Hepatitis B Surface Antigen (HBsAg)", "canonical_name": "HBsAg", "value": "Non-Reactive", "value_type": "qualitative", "unit": None, "reference_low": None, "reference_high": None, "reference_text": "Non-Reactive", "correct_flag": "normal"},
            {"test_name": "Hepatitis C Virus (HCV) Antibody", "canonical_name": "HCV Antibody", "value": "Non-Reactive", "value_type": "qualitative", "unit": None, "reference_low": None, "reference_high": None, "reference_text": "Non-Reactive", "correct_flag": "normal"},
            {"test_name": "Malarial Parasites (Smear)", "canonical_name": "Malarial Parasites", "value": "Not Detected", "value_type": "qualitative", "unit": None, "reference_low": None, "reference_high": None, "reference_text": "Not Detected", "correct_flag": "normal"},
            {"test_name": "Urine Protein / Albumin", "canonical_name": "Urine Albumin", "value": "Nil", "value_type": "qualitative", "unit": None, "reference_low": None, "reference_high": None, "reference_text": "Nil / Negative", "correct_flag": "normal"},
            {"test_name": "Platelets on Peripheral Smear", "canonical_name": "Platelets in Smear", "value": "Adequate", "value_type": "qualitative", "unit": None, "reference_low": None, "reference_high": None, "reference_text": "Adequate", "correct_flag": "normal"},
        ],
    },
    {
        "id": "doc_07_lakh_notation_clean",
        "title": "Hematology Analysis with Indian Lakh Notation",
        "patient": {"name": "Karan Kapoor", "age": 35, "gender": "Male", "date": "2026-04-02"},
        "lab": "Zenith Pathology & Clinical Labs",
        "doc": "Dr. Arvind Swaminathan",
        "font": "Times-Roman",
        "tests": [
            {"test_name": "Hemoglobin (Hb)", "canonical_name": "Hemoglobin", "value": 9.4, "value_type": "numeric", "unit": "gm%", "reference_low": 13.5, "reference_high": 17.5, "reference_text": "13.5 - 17.5", "correct_flag": "low"},
            {"test_name": "Total RBC Count", "canonical_name": "Total RBC Count", "value": 3.82, "value_type": "numeric", "unit": "mill/cmm", "reference_low": 4.5, "reference_high": 5.9, "reference_text": "4.5 - 5.9", "correct_flag": "low"},
            {"test_name": "Total WBC Count", "canonical_name": "Total WBC Count", "value": 11800, "value_type": "numeric", "unit": "/cmm", "reference_low": 4000, "reference_high": 11000, "reference_text": "4000 - 11000", "correct_flag": "high"},
            {"test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "0.95 Lakhs", "value_type": "lakh", "unit": "Lakhs/c.mm", "reference_low": 1.5, "reference_high": 4.5, "reference_text": "1.50 - 4.50 Lakhs", "correct_flag": "low"},
            {"test_name": "Band Cells", "canonical_name": "Band Cells", "value": 2, "value_type": "numeric", "unit": "%", "reference_low": 0, "reference_high": 6, "reference_text": "00 - 06 %", "correct_flag": "normal"},
            {"test_name": "Erythrocyte Sedimentation Rate (ESR)", "canonical_name": "ESR", "value": 36, "value_type": "numeric", "unit": "mm/hr", "reference_low": 0, "reference_high": 15, "reference_text": "0 - 15", "correct_flag": "high"},
        ],
    },
    {
        "id": "doc_08_tiered_metabolic_clean",
        "title": "Micronutrient & Tiered Reference Ranges Panel",
        "patient": {"name": "Neha Gupta", "age": 38, "gender": "Female", "date": "2026-04-10"},
        "lab": "MetroHealth Diagnostic Center",
        "doc": "Dr. Shalini Kulkarni",
        "font": "Helvetica",
        "tests": [
            {"test_name": "25-OH Vitamin D Total", "canonical_name": "Vitamin D", "value": 14.8, "value_type": "numeric", "unit": "ng/mL", "reference_low": 30.0, "reference_high": 100.0, "reference_text": "< 20.0 Deficiency; 20.0-30.0 Insufficiency; 30.0-100.0 Sufficiency; > 100.0 Toxicity", "correct_flag": "low"},
            {"test_name": "Vitamin B12 (Cyanocobalamin)", "canonical_name": "Vitamin B12", "value": 158.0, "value_type": "numeric", "unit": "pg/mL", "reference_low": 211.0, "reference_high": 911.0, "reference_text": "< 200.0 Low; 211.0 - 911.0 Normal", "correct_flag": "low"},
            {"test_name": "Serum Ferritin", "canonical_name": "Serum Ferritin", "value": 11.2, "value_type": "numeric", "unit": "ng/mL", "reference_low": 15.0, "reference_high": 150.0, "reference_text": "15.0 - 150.0", "correct_flag": "low"},
            {"test_name": "Serum Calcium", "canonical_name": "Serum Calcium", "value": 9.2, "value_type": "numeric", "unit": "mg/dL", "reference_low": 8.8, "reference_high": 10.2, "reference_text": "8.8 - 10.2", "correct_flag": "normal"},
            {"test_name": "Serum Inorganic Phosphorus", "canonical_name": "Serum Phosphorus", "value": 3.4, "value_type": "numeric", "unit": "mg/dL", "reference_low": 2.5, "reference_high": 4.5, "reference_text": "2.5 - 4.5", "correct_flag": "normal"},
            {"test_name": "Alkaline Phosphatase (ALP)", "canonical_name": "Alkaline Phosphatase", "value": 78, "value_type": "numeric", "unit": "U/L", "reference_low": 35, "reference_high": 104, "reference_text": "35 - 104", "correct_flag": "normal"},
        ],
    },
]

# 4 degraded document specifications mapped from clean profiles with phone-photo artifacts
DEGRADED_SPECS = [
    {
        "id": "doc_09_cbc_degraded",
        "base_doc": "doc_01_cbc_clean",
        "title": "Complete Blood Count (CBC) - Photographed Smartphone Sample",
        "rotation_deg": 5.2,
        "blur_ksize": 3,
        "jpeg_quality": 45,
        "perspective": True,
        "shadow": True,
    },
    {
        "id": "doc_10_lipid_degraded",
        "base_doc": "doc_02_lipid_clean",
        "title": "Lipid Profile - Photographed Clinical Specimen",
        "rotation_deg": -6.0,
        "blur_ksize": 3,
        "jpeg_quality": 40,
        "perspective": True,
        "shadow": True,
    },
    {
        "id": "doc_11_renal_degraded",
        "base_doc": "doc_05_renal_clean",
        "title": "Renal & Electrolytes - Skewed Camera Photo",
        "rotation_deg": 6.8,
        "blur_ksize": 5,
        "jpeg_quality": 42,
        "perspective": True,
        "shadow": True,
    },
    {
        "id": "doc_12_diabetic_degraded",
        "base_doc": "doc_04_diabetic_clean",
        "title": "Glycemic Profile - Smartphone Capture with Lighting Shadow",
        "rotation_deg": -4.8,
        "blur_ksize": 3,
        "jpeg_quality": 48,
        "perspective": True,
        "shadow": True,
    },
]


def render_pdf_clean(spec: Dict[str, Any], output_path: Path) -> None:
    """Renders a structured, realistic clinical laboratory report PDF using ReportLab."""
    check_data_guard(output_path)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    font_family = spec.get("font", "Helvetica")

    header_style = ParagraphStyle(
        "HeaderLab",
        fontName=f"{font_family}-Bold" if f"{font_family}-Bold" in styles else font_family,
        fontSize=15,
        leading=18,
        textColor=colors.HexColor("#1A2B4C"),
        alignment=1,
    )
    subhead_style = ParagraphStyle(
        "SubHeaderLab",
        fontName=font_family,
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#4A5568"),
        alignment=1,
    )
    meta_style = ParagraphStyle(
        "MetaText",
        fontName=font_family,
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#2D3748"),
    )
    table_hdr_style = ParagraphStyle(
        "TblHdr",
        fontName=f"{font_family}-Bold" if f"{font_family}-Bold" in styles else font_family,
        fontSize=8.5,
        leading=10,
        textColor=colors.white,
    )
    cell_style = ParagraphStyle(
        "TblCell",
        fontName=font_family,
        fontSize=8.5,
        leading=10.5,
        textColor=colors.HexColor("#1A202C"),
    )
    flag_high_style = ParagraphStyle(
        "FlagHigh",
        fontName=f"{font_family}-Bold" if f"{font_family}-Bold" in styles else font_family,
        fontSize=8.5,
        leading=10.5,
        textColor=colors.HexColor("#C53030"),
    )
    flag_low_style = ParagraphStyle(
        "FlagLow",
        fontName=f"{font_family}-Bold" if f"{font_family}-Bold" in styles else font_family,
        fontSize=8.5,
        leading=10.5,
        textColor=colors.HexColor("#2B6CB0"),
    )

    story = []

    # 1. Letterhead
    story.append(Paragraph(spec["lab"].upper(), header_style))
    story.append(
        Paragraph(
            "NABH & NABL ACCREDITED CLINICAL REFERENCE LABORATORY &bull; LICENSE # NABL-2026-SYNTH-994",
            subhead_style,
        )
    )
    story.append(Paragraph("Automated Clinical Diagnostics & Molecular Pathology", subhead_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1A2B4C")))
    story.append(Spacer(1, 8))

    # 2. Patient & Referring Doctor Information Banner
    p = spec["patient"]
    meta_data = [
        [
            Paragraph(f"<b>Patient Name:</b> {p['name']}", meta_style),
            Paragraph(f"<b>Report ID:</b> SYNTH-{spec['id'][-8:].upper()}", meta_style),
            Paragraph(f"<b>Collected:</b> {p['date']} 08:30", meta_style),
        ],
        [
            Paragraph(f"<b>Age / Gender:</b> {p['age']} Yrs / {p['gender']}", meta_style),
            Paragraph(f"<b>Referred By:</b> {spec['doc']}", meta_style),
            Paragraph(f"<b>Reported:</b> {p['date']} 14:15", meta_style),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[200, 180, 160])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#EDF2F7")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 12))

    # 3. Department Title
    dept_style = ParagraphStyle(
        "DeptTitle",
        fontName=f"{font_family}-Bold" if f"{font_family}-Bold" in styles else font_family,
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#2C5282"),
    )
    story.append(Paragraph(f"DEPARTMENT OF LABORATORY MEDICINE &mdash; {spec['title'].upper()}", dept_style))
    story.append(Spacer(1, 6))

    # 4. Results Table
    table_rows = [
        [
            Paragraph("INVESTIGATION / TEST PARAMETER", table_hdr_style),
            Paragraph("RESULT", table_hdr_style),
            Paragraph("UNIT", table_hdr_style),
            Paragraph("BIOLOGICAL REFERENCE INTERVAL", table_hdr_style),
            Paragraph("FLAG", table_hdr_style),
        ]
    ]

    for item in spec["tests"]:
        val_str = str(item["value"])
        unit_str = item["unit"] or "---"
        ref_str = item["reference_text"] or "---"
        flag = item["correct_flag"].upper()

        if flag == "HIGH":
            flag_p = Paragraph(f"<b>{flag} &uarr;</b>", flag_high_style)
            val_p = Paragraph(f"<b>{val_str}</b>", flag_high_style)
        elif flag == "LOW":
            flag_p = Paragraph(f"<b>{flag} &darr;</b>", flag_low_style)
            val_p = Paragraph(f"<b>{val_str}</b>", flag_low_style)
        else:
            flag_p = Paragraph("Normal", cell_style)
            val_p = Paragraph(val_str, cell_style)

        table_rows.append([
            Paragraph(item["test_name"], cell_style),
            val_p,
            Paragraph(unit_str, cell_style),
            Paragraph(ref_str, cell_style),
            flag_p,
        ])

    results_table = Table(table_rows, colWidths=[180, 75, 75, 150, 60])
    results_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(results_table)
    story.append(Spacer(1, 16))

    # 5. Footer & End of Report
    eor_style = ParagraphStyle(
        "EOR",
        fontName=font_family,
        fontSize=8,
        leading=10,
        alignment=1,
        textColor=colors.HexColor("#718096"),
    )
    story.append(Paragraph("*** END OF LABORATORY REPORT ***", eor_style))
    story.append(Spacer(1, 12))

    sig_data = [
        [
            Paragraph("Medical Lab Technologist<br/>B.Sc. (MLT)", meta_style),
            Paragraph("Verified By:<br/>Senior Biochemist", meta_style),
            Paragraph("Authorized Signatory:<br/>Consultant Pathologist, M.D.", meta_style),
        ]
    ]
    sig_table = Table(sig_data, colWidths=[180, 180, 180])
    sig_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(sig_table)

    doc.build(story)


def apply_phone_photo_degradation(
    clean_pdf_path: Path,
    out_pdf_path: Path,
    rotation_deg: float,
    blur_ksize: int,
    jpeg_quality: int,
    perspective: bool = True,
    shadow: bool = True,
) -> None:
    """Applies realistic camera phone capture artifacts: rotation, perspective warp, shadow, blur, and JPEG compression."""
    check_data_guard(clean_pdf_path)
    check_data_guard(out_pdf_path)

    # 1. Render PDF page 1 to PIL image at 200 DPI
    pdf = pdfium.PdfDocument(str(clean_pdf_path))
    page = pdf[0]
    bitmap = page.render(scale=2.78)  # ~200 DPI
    pil_img = bitmap.to_pil()
    pdf.close()

    # Convert to OpenCV BGR
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    # 2. Add realistic white/desk margin around document
    margin = 80
    canvas = np.full((h + 2 * margin, w + 2 * margin, 3), 245, dtype=np.uint8)
    canvas[margin : margin + h, margin : margin + w] = img
    ch, cw = canvas.shape[:2]

    # 3. Slight Perspective Warp (simulates holding smartphone at slight angle)
    if perspective:
        dx1, dy1 = random.randint(10, 25), random.randint(10, 25)
        dx2, dy2 = random.randint(10, 25), random.randint(10, 25)
        pts1 = np.float32([[0, 0], [cw - 1, 0], [0, ch - 1], [cw - 1, ch - 1]])
        pts2 = np.float32([
            [dx1, dy1],
            [cw - 1 - dx2, dy2],
            [dy2, ch - 1 - dx1],
            [cw - 1 - dy1, ch - 1 - dx2],
        ])
        matrix = cv2.getPerspectiveTransform(pts1, pts2)
        canvas = cv2.warpPerspective(canvas, matrix, (cw, ch), borderValue=(240, 240, 240))

    # 4. Rotation (3 to 8 degrees)
    center = (cw // 2, ch // 2)
    rot_mat = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
    canvas = cv2.warpAffine(canvas, rot_mat, (cw, ch), borderValue=(240, 240, 240))

    # 5. Non-uniform lighting / diagonal shadow gradient
    if shadow:
        grad_x = np.linspace(0.72, 1.05, cw)
        grad_y = np.linspace(0.80, 1.02, ch)
        grid_x, grid_y = np.meshgrid(grad_x, grad_y)
        shadow_mask = np.clip(grid_x * grid_y, 0.65, 1.05)[:, :, np.newaxis]
        canvas = np.clip(canvas.astype(np.float32) * shadow_mask, 0, 255).astype(np.uint8)

    # 6. Subtle Gaussian blur
    if blur_ksize > 1:
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        canvas = cv2.GaussianBlur(canvas, (blur_ksize, blur_ksize), 0)

    # 7. JPEG compression artifacts
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    _, enc_data = cv2.imencode(".jpg", canvas, encode_param)
    canvas = cv2.imdecode(enc_data, cv2.IMREAD_COLOR)

    # Convert back to PIL and save as PDF
    degraded_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(degraded_rgb)
    out_pil.save(str(out_pdf_path), "PDF", resolution=150.0)


def generate_full_dataset() -> Dict[str, Any]:
    """Generates all 12 evaluation lab reports and manifests."""
    EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    manifest_docs: List[Dict[str, Any]] = []

    # Map of base specs by id
    spec_map = {spec["id"]: spec for spec in DOC_SPECS}

    # 1. Generate 8 clean PDFs and answer keys
    for spec in DOC_SPECS:
        pdf_path = EVAL_DATA_DIR / f"{spec['id']}.pdf"
        json_path = EVAL_DATA_DIR / f"{spec['id']}.json"

        render_pdf_clean(spec, pdf_path)

        answer_key = {
            "document_id": spec["id"],
            "title": spec["title"],
            "quality": "clean",
            "patient": spec["patient"],
            "laboratory": spec["lab"],
            "referring_doctor": spec["doc"],
            "test_count": len(spec["tests"]),
            "tests": spec["tests"],
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(answer_key, f, indent=2)

        manifest_docs.append({
            "id": spec["id"],
            "title": spec["title"],
            "quality": "clean",
            "pdf_file": f"{spec['id']}.pdf",
            "json_file": f"{spec['id']}.json",
            "test_count": len(spec["tests"]),
            "quick_mode": spec["id"] in {"doc_01_cbc_clean", "doc_02_lipid_clean", "doc_05_renal_clean"},
        })

    # 2. Generate 4 degraded phone-photo PDFs and answer keys
    for deg in DEGRADED_SPECS:
        base_spec = spec_map[deg["base_doc"]]
        clean_pdf_path = EVAL_DATA_DIR / f"{base_spec['id']}.pdf"
        deg_pdf_path = EVAL_DATA_DIR / f"{deg['id']}.pdf"
        deg_json_path = EVAL_DATA_DIR / f"{deg['id']}.json"

        apply_phone_photo_degradation(
            clean_pdf_path=clean_pdf_path,
            out_pdf_path=deg_pdf_path,
            rotation_deg=deg["rotation_deg"],
            blur_ksize=deg["blur_ksize"],
            jpeg_quality=deg["jpeg_quality"],
            perspective=deg["perspective"],
            shadow=deg["shadow"],
        )

        deg_answer_key = {
            "document_id": deg["id"],
            "base_document_id": base_spec["id"],
            "title": deg["title"],
            "quality": "degraded",
            "patient": base_spec["patient"],
            "laboratory": base_spec["lab"],
            "referring_doctor": base_spec["doc"],
            "artifacts": {
                "rotation_deg": deg["rotation_deg"],
                "blur_ksize": deg["blur_ksize"],
                "jpeg_quality": deg["jpeg_quality"],
            },
            "test_count": len(base_spec["tests"]),
            "tests": base_spec["tests"],
        }
        with open(deg_json_path, "w", encoding="utf-8") as f:
            json.dump(deg_answer_key, f, indent=2)

        manifest_docs.append({
            "id": deg["id"],
            "title": deg["title"],
            "quality": "degraded",
            "pdf_file": f"{deg['id']}.pdf",
            "json_file": f"{deg['id']}.json",
            "test_count": len(base_spec["tests"]),
            "quick_mode": deg["id"] in {"doc_09_cbc_degraded", "doc_10_lipid_degraded", "doc_11_renal_degraded"},
        })

    manifest = {
        "version": "1.0",
        "total_documents": len(manifest_docs),
        "clean_documents": sum(1 for d in manifest_docs if d["quality"] == "clean"),
        "degraded_documents": sum(1 for d in manifest_docs if d["quality"] == "degraded"),
        "documents": manifest_docs,
    }

    manifest_path = EVAL_DATA_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    m = generate_full_dataset()
    print(f"Generated {m['total_documents']} documents ({m['clean_documents']} clean, {m['degraded_documents']} degraded) in {EVAL_DATA_DIR}")
