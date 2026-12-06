import json
from pathlib import Path

import numpy as np
import pandas as pd

from medguard.preprocessing.time_series import FEATURE_COLUMNS

root = Path(__file__).resolve().parents[1] / "data" / "processed"
root.mkdir(parents=True, exist_ok=True)

marker = root / "SYNTHETIC_DEMO"

if any(root.iterdir()) and not marker.exists():
    raise RuntimeError("Refusing to overwrite existing research data")

rng = np.random.default_rng(42)

defaults = {
    "heart_rate": 80, "sbp": 120, "dbp": 75,
    "map": 85, "resp_rate": 18,
    "temperature": 37, "spo2": 98, "gcs": 15,
    "glucose": 100, "creatinine": 0.9,
    "hemoglobin": 13.5, "wbc": 7.5,
    "platelets": 220, "sodium": 140,
    "potassium": 4, "bicarbonate": 24,
    "lactate": 1.2, "bun": 15
}

means = {
    "heart_rate": 80, "sbp": 120, "dbp": 70,
    "map": 85, "spo2": 97, "resp_rate": 18,
    "gcs": 14, "lactate": 1.5,
    "creatinine": 1.0, "hemoglobin": 11
}

stds = {
    "heart_rate": 20, "sbp": 25, "dbp": 15,
    "map": 18, "spo2": 4, "resp_rate": 5,
    "gcs": 3, "lactate": 1.5,
    "creatinine": 1.2, "hemoglobin": 3
}

profiles = [
    {},
    {"heart_rate": 99, "map": 78, "spo2": 92,
     "resp_rate": 24, "lactate": 2.4},
    {"heart_rate": 119, "map": 66, "spo2": 89,
     "resp_rate": 29, "gcs": 12, "lactate": 3.6},
    {"heart_rate": 137, "map": 54, "spo2": 85,
     "resp_rate": 34, "gcs": 8, "lactate": 5.8}
]

n = 18
X = np.zeros((n, 24, len(FEATURE_COLUMNS)), dtype=np.float32)
mask = np.ones_like(X)
y = np.zeros((n, 4), dtype=np.int32)

patients = []
notes = []

for i in range(n):
    severity = i % 4
    values = {**defaults, **profiles[severity]}

    patients.append({
        "subject_id": 900001 + i,
        "stay_id": 990001 + i,
        "age": int(rng.integers(35, 86)),
        "gender": "M" if i % 2 == 0 else "F",
        "icu_type": ["MICU", "SICU", "CCU"][i % 3],
        "admission_type": "EMERGENCY",
        "mortality_48h": 0
    })

    notes.append(
        "SYNTHETIC DEMONSTRATION CASE. "
        f"Artificial scenario {severity + 1}. "
        "No real patient or observed outcome."
    )

    for h in range(24):
        for j, k in enumerate(FEATURE_COLUMNS):
            v = values[k]
            v += rng.normal(0, max(abs(v) * 0.01, 0.01))

            if k in means:
                v = (v - means[k]) / stds[k]

            X[i, h, j] = v

marker.write_text("Synthetic educational demonstration only.")

pd.DataFrame(patients).to_parquet(
    root / "patients_test.parquet", index=False
)

np.save(root / "X_test.npy", X)
np.save(root / "mask_test.npy", mask)
np.save(root / "y_test.npy", y)

(root / "texts_test.json").write_text(json.dumps(notes))

print("Synthetic dataset generated:", X.shape)
