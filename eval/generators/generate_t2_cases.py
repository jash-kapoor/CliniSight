"""Generates 60 isolated flagging cases for Task 2 (Flagging in isolation).

Cases cover:
- Normal clinical ranges across diverse panels
- Boundary threshold tests (e.g., 13.4 vs 13.5, 17.0 vs 17.1, 5.0 vs 5.1)
- Indian lakh platelet notation ("1.40 Lac", "2.10 Lakhs", "4.60 Lac")
- Leading zeros in reference ranges ("00 - 06 %", "00 - 01 %")
- Different unit formats (e.g. g/dL vs gm%, mmol/L vs mg/dL)
- Qualitative results ("Negative", "Positive", "Non-Reactive", "Reactive", "Adequate")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

EVAL_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CASES: List[Dict[str, Any]] = [
    # 1. Boundary cases around low reference limit (15 cases)
    {"id": "b_01", "type": "boundary", "test_name": "Hemoglobin", "canonical_name": "Hemoglobin", "value": 13.4, "unit": "g/dL", "reference_range": "13.5 - 17.5", "expected_flag": "low"},
    {"id": "b_02", "type": "boundary", "test_name": "Hemoglobin", "canonical_name": "Hemoglobin", "value": 13.5, "unit": "g/dL", "reference_range": "13.5 - 17.5", "expected_flag": "normal"},
    {"id": "b_03", "type": "boundary", "test_name": "Hemoglobin", "canonical_name": "Hemoglobin", "value": 17.5, "unit": "g/dL", "reference_range": "13.5 - 17.5", "expected_flag": "normal"},
    {"id": "b_04", "type": "boundary", "test_name": "Hemoglobin", "canonical_name": "Hemoglobin", "value": 17.6, "unit": "g/dL", "reference_range": "13.5 - 17.5", "expected_flag": "high"},
    {"id": "b_05", "type": "boundary", "test_name": "Serum Potassium", "canonical_name": "Serum Potassium", "value": 3.4, "unit": "mEq/L", "reference_range": "3.5 - 5.0", "expected_flag": "low"},
    {"id": "b_06", "type": "boundary", "test_name": "Serum Potassium", "canonical_name": "Serum Potassium", "value": 3.5, "unit": "mEq/L", "reference_range": "3.5 - 5.0", "expected_flag": "normal"},
    {"id": "b_07", "type": "boundary", "test_name": "Serum Potassium", "canonical_name": "Serum Potassium", "value": 5.0, "unit": "mEq/L", "reference_range": "3.5 - 5.0", "expected_flag": "normal"},
    {"id": "b_08", "type": "boundary", "test_name": "Serum Potassium", "canonical_name": "Serum Potassium", "value": 5.1, "unit": "mEq/L", "reference_range": "3.5 - 5.0", "expected_flag": "high"},
    {"id": "b_09", "type": "boundary", "test_name": "Fasting Blood Glucose", "canonical_name": "Fasting Blood Sugar", "value": 99.0, "unit": "mg/dL", "reference_range": "70.0 - 100.0", "expected_flag": "normal"},
    {"id": "b_10", "type": "boundary", "test_name": "Fasting Blood Glucose", "canonical_name": "Fasting Blood Sugar", "value": 100.0, "unit": "mg/dL", "reference_range": "70.0 - 100.0", "expected_flag": "normal"},
    {"id": "b_11", "type": "boundary", "test_name": "Fasting Blood Glucose", "canonical_name": "Fasting Blood Sugar", "value": 101.0, "unit": "mg/dL", "reference_range": "70.0 - 100.0", "expected_flag": "high"},
    {"id": "b_12", "type": "boundary", "test_name": "Serum Calcium", "canonical_name": "Serum Calcium", "value": 8.7, "unit": "mg/dL", "reference_range": "8.8 - 10.2", "expected_flag": "low"},
    {"id": "b_13", "type": "boundary", "test_name": "Serum Calcium", "canonical_name": "Serum Calcium", "value": 8.8, "unit": "mg/dL", "reference_range": "8.8 - 10.2", "expected_flag": "normal"},
    {"id": "b_14", "type": "boundary", "test_name": "Serum Calcium", "canonical_name": "Serum Calcium", "value": 10.2, "unit": "mg/dL", "reference_range": "8.8 - 10.2", "expected_flag": "normal"},
    {"id": "b_15", "type": "boundary", "test_name": "Serum Calcium", "canonical_name": "Serum Calcium", "value": 10.3, "unit": "mg/dL", "reference_range": "8.8 - 10.2", "expected_flag": "high"},

    # 2. Indian Lakh / Lac notation cases (10 cases)
    {"id": "l_01", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "1.40 Lac", "unit": "Lac/c.mm", "reference_range": "1.50 - 4.50 Lac", "expected_flag": "low"},
    {"id": "l_02", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "1.50 Lac", "unit": "Lac/c.mm", "reference_range": "1.50 - 4.50 Lac", "expected_flag": "normal"},
    {"id": "l_03", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "2.50 Lac", "unit": "Lac/c.mm", "reference_range": "1.50 - 4.50 Lac", "expected_flag": "normal"},
    {"id": "l_04", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "4.50 Lac", "unit": "Lac/c.mm", "reference_range": "1.50 - 4.50 Lac", "expected_flag": "normal"},
    {"id": "l_05", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "4.80 Lac", "unit": "Lac/c.mm", "reference_range": "1.50 - 4.50 Lac", "expected_flag": "high"},
    {"id": "l_06", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "0.95 Lakhs", "unit": "Lakhs/c.mm", "reference_range": "1.50 - 4.50 Lakhs", "expected_flag": "low"},
    {"id": "l_07", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "1.85 Lakhs", "unit": "Lakhs/c.mm", "reference_range": "1.50 - 4.50 Lakhs", "expected_flag": "normal"},
    {"id": "l_08", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "5.10 Lakhs", "unit": "Lakhs/c.mm", "reference_range": "1.50 - 4.50 Lakhs", "expected_flag": "high"},
    {"id": "l_09", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "140000", "unit": "/cmm", "reference_range": "1.50 - 4.50 Lakhs", "expected_flag": "low"},
    {"id": "l_10", "type": "lakh_notation", "test_name": "Platelet Count", "canonical_name": "Platelet Count", "value": "250000", "unit": "/cmm", "reference_range": "1.50 - 4.50 Lac", "expected_flag": "normal"},

    # 3. Leading zeros in reference ranges & differential count (10 cases)
    {"id": "z_01", "type": "leading_zeros", "test_name": "Band Cells", "canonical_name": "Band Cells", "value": 0, "unit": "%", "reference_range": "00 - 06 %", "expected_flag": "normal"},
    {"id": "z_02", "type": "leading_zeros", "test_name": "Band Cells", "canonical_name": "Band Cells", "value": 4, "unit": "%", "reference_range": "00 - 06 %", "expected_flag": "normal"},
    {"id": "z_03", "type": "leading_zeros", "test_name": "Band Cells", "canonical_name": "Band Cells", "value": 6, "unit": "%", "reference_range": "00 - 06 %", "expected_flag": "normal"},
    {"id": "z_04", "type": "leading_zeros", "test_name": "Band Cells", "canonical_name": "Band Cells", "value": 8, "unit": "%", "reference_range": "00 - 06 %", "expected_flag": "high"},
    {"id": "z_05", "type": "leading_zeros", "test_name": "Basophils", "canonical_name": "Basophils", "value": 0, "unit": "%", "reference_range": "00 - 01 %", "expected_flag": "normal"},
    {"id": "z_06", "type": "leading_zeros", "test_name": "Basophils", "canonical_name": "Basophils", "value": 1, "unit": "%", "reference_range": "00 - 01 %", "expected_flag": "normal"},
    {"id": "z_07", "type": "leading_zeros", "test_name": "Basophils", "canonical_name": "Basophils", "value": 2, "unit": "%", "reference_range": "00 - 01 %", "expected_flag": "high"},
    {"id": "z_08", "type": "leading_zeros", "test_name": "Eosinophils", "canonical_name": "Eosinophils", "value": "03", "unit": "%", "reference_range": "01 - 06 %", "expected_flag": "normal"},
    {"id": "z_09", "type": "leading_zeros", "test_name": "Monocytes", "canonical_name": "Monocytes", "value": "01", "unit": "%", "reference_range": "02 - 08 %", "expected_flag": "low"},
    {"id": "z_10", "type": "leading_zeros", "test_name": "Monocytes", "canonical_name": "Monocytes", "value": "09", "unit": "%", "reference_range": "02 - 08 %", "expected_flag": "high"},

    # 4. Same value in different unit representations & single-bound limits (10 cases)
    {"id": "u_01", "type": "unit_representation", "test_name": "Hemoglobin", "canonical_name": "Hemoglobin", "value": 14.2, "unit": "gm%", "reference_range": "13.0 - 17.0 gm%", "expected_flag": "normal"},
    {"id": "u_02", "type": "unit_representation", "test_name": "Hemoglobin", "canonical_name": "Hemoglobin", "value": 14.2, "unit": "g/dL", "reference_range": "13.0 - 17.0 g/dL", "expected_flag": "normal"},
    {"id": "u_03", "type": "unit_representation", "test_name": "Total Cholesterol", "canonical_name": "Total Cholesterol", "value": 220, "unit": "mg/dL", "reference_range": "< 200.0", "expected_flag": "high"},
    {"id": "u_04", "type": "unit_representation", "test_name": "Total Cholesterol", "canonical_name": "Total Cholesterol", "value": 180, "unit": "mg/dL", "reference_range": "< 200.0", "expected_flag": "normal"},
    {"id": "u_05", "type": "unit_representation", "test_name": "HDL Cholesterol", "canonical_name": "HDL Cholesterol", "value": 35, "unit": "mg/dL", "reference_range": "> 40.0", "expected_flag": "low"},
    {"id": "u_06", "type": "unit_representation", "test_name": "HDL Cholesterol", "canonical_name": "HDL Cholesterol", "value": 55, "unit": "mg/dL", "reference_range": "> 40.0", "expected_flag": "normal"},
    {"id": "u_07", "type": "unit_representation", "test_name": "Triglycerides", "canonical_name": "Triglycerides", "value": 140, "unit": "mg/dL", "reference_range": "< 150", "expected_flag": "normal"},
    {"id": "u_08", "type": "unit_representation", "test_name": "Triglycerides", "canonical_name": "Triglycerides", "value": 160, "unit": "mg/dL", "reference_range": "< 150", "expected_flag": "high"},
    {"id": "u_09", "type": "unit_representation", "test_name": "Serum Creatinine", "canonical_name": "Serum Creatinine", "value": 0.85, "unit": "mg/dL", "reference_range": "0.60 - 1.20", "expected_flag": "normal"},
    {"id": "u_10", "type": "unit_representation", "test_name": "Serum Creatinine", "canonical_name": "Serum Creatinine", "value": 1.65, "unit": "mg/dL", "reference_range": "0.60 - 1.20", "expected_flag": "high"},

    # 5. Qualitative tests (10 cases)
    {"id": "q_01", "type": "qualitative", "test_name": "Urine Pregnancy Test", "canonical_name": "Urine Pregnancy Test", "value": "Negative", "unit": None, "reference_range": "Negative", "expected_flag": "normal"},
    {"id": "q_02", "type": "qualitative", "test_name": "Urine Pregnancy Test", "canonical_name": "Urine Pregnancy Test", "value": "Positive", "unit": None, "reference_range": "Negative", "expected_flag": "high"},
    {"id": "q_03", "type": "qualitative", "test_name": "HBsAg", "canonical_name": "HBsAg", "value": "Non-Reactive", "unit": None, "reference_range": "Non-Reactive", "expected_flag": "normal"},
    {"id": "q_04", "type": "qualitative", "test_name": "HBsAg", "canonical_name": "HBsAg", "value": "Reactive", "unit": None, "reference_range": "Non-Reactive", "expected_flag": "high"},
    {"id": "q_05", "type": "qualitative", "test_name": "Malarial Parasites", "canonical_name": "Malarial Parasites", "value": "Not Detected", "unit": None, "reference_range": "Not Detected", "expected_flag": "normal"},
    {"id": "q_06", "type": "qualitative", "test_name": "Malarial Parasites", "canonical_name": "Malarial Parasites", "value": "P. vivax detected", "unit": None, "reference_range": "Not Detected", "expected_flag": "high"},
    {"id": "q_07", "type": "qualitative", "test_name": "Urine Albumin", "canonical_name": "Urine Albumin", "value": "Nil", "unit": None, "reference_range": "Nil / Negative", "expected_flag": "normal"},
    {"id": "q_08", "type": "qualitative", "test_name": "Urine Albumin", "canonical_name": "Urine Albumin", "value": "++ (Moderate)", "unit": None, "reference_range": "Nil / Negative", "expected_flag": "high"},
    {"id": "q_09", "type": "qualitative", "test_name": "Platelets in Smear", "canonical_name": "Platelets in Smear", "value": "Adequate", "unit": None, "reference_range": "Adequate", "expected_flag": "normal"},
    {"id": "q_10", "type": "qualitative", "test_name": "Platelets in Smear", "canonical_name": "Platelets in Smear", "value": "Markedly Reduced", "unit": None, "reference_range": "Adequate", "expected_flag": "low"},

    # 6. Standard Normal Checks across panels (5 cases)
    {"id": "n_01", "type": "standard_normal", "test_name": "Total WBC Count", "canonical_name": "Total WBC Count", "value": 6800, "unit": "/cmm", "reference_range": "4000 - 11000", "expected_flag": "normal"},
    {"id": "n_02", "type": "standard_normal", "test_name": "Serum Sodium", "canonical_name": "Serum Sodium", "value": 140, "unit": "mEq/L", "reference_range": "135 - 145", "expected_flag": "normal"},
    {"id": "n_03", "type": "standard_normal", "test_name": "Serum Chloride", "canonical_name": "Serum Chloride", "value": 102, "unit": "mEq/L", "reference_range": "98 - 107", "expected_flag": "normal"},
    {"id": "n_04", "type": "standard_normal", "test_name": "TSH", "canonical_name": "TSH", "value": 2.15, "unit": "uIU/mL", "reference_range": "0.35 - 4.94", "expected_flag": "normal"},
    {"id": "n_05", "type": "standard_normal", "test_name": "HbA1c", "canonical_name": "HbA1c", "value": 5.2, "unit": "%", "reference_range": "4.0 - 5.6", "expected_flag": "normal"},
]


def generate_t2_cases_file() -> Path:
    """Writes the 60 cases to eval/data/t2_cases.json."""
    EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DATA_DIR / "t2_cases.json"
    data = {
        "count": len(CASES),
        "cases": CASES,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return out_path


if __name__ == "__main__":
    p = generate_t2_cases_file()
    print(f"Generated {len(CASES)} Task 2 test cases in {p}")
