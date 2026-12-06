"""Проверка скачанных моделей: пересчитывает метрики на тесте локально и сверяет с Colab.

    python tools/verify_models.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metrics import all_metrics  # noqa: E402
from predictor import FlightDelayPredictor  # noqa: E402

fp = FlightDelayPredictor()
test = fp.flights[fp.flights["split"] == "test"].sort_index()
ref = fp.comparison().set_index("model")
rows = []
for name in fp.available_models():
    prob, minutes = fp.predict(name, test)
    thr = float(ref.loc[name, "cls_threshold"]) if name in ref.index else fp.threshold(name)
    m = all_metrics(test["DEP_DEL15"].to_numpy(), prob, test["DEP_DELAY_MIN"].to_numpy(), minutes, thr)
    r = {"model": name, "pr_auc": m["cls_pr_auc"], "roc_auc": m["cls_roc_auc"], "f1": m["cls_f1"],
         "mae_min": m["reg_mae_min"]}
    if name in ref.index:
        r["pr_auc_colab"] = ref.loc[name, "cls_pr_auc"]
        r["mae_colab"] = ref.loc[name, "reg_mae_min"]
        r["diff_pr_auc"] = abs(r["pr_auc"] - r["pr_auc_colab"])
    rows.append(r)
    print(name, "ok", flush=True)

out = pd.DataFrame(rows)
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
bad = out[out.get("diff_pr_auc", pd.Series(dtype=float)) > 0.005]
print("\nВСЁ СОВПАДАЕТ" if bad.empty else f"\nРАСХОЖДЕНИЕ: {list(bad['model'])}")
