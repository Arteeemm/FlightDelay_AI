"""Классические модели для сравнения (baseline) — на тех же признаках и том же разбиении.

  * Naive            — вероятность = доля задержек в train, минуты = медиана train
  * LogReg + Ridge   — линейные модели (последовательность «сплющена» в вектор)
  * HistGradBoosting — градиентный бустинг sklearn (аналог LightGBM/CatBoost)

  python src/baselines.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parent))
from config import MODELS_DIR, RESULTS_DIR, SEQ_STEPS  # noqa: E402
from features import reg_to_minutes  # noqa: E402
from metrics import all_metrics, best_threshold  # noqa: E402
from train import SEED, load_data  # noqa: E402


def flat(X, cat_cols):
    n = len(X["num"])
    dense = np.hstack([X["seq"].reshape(n, -1), X["num"]])
    cats = np.stack([X[c] for c in cat_cols], axis=1)
    # HistGB поддерживает <= 255 категорий: самые редкие (коды по частоте) -> общая корзина 254
    cats = np.minimum(cats, 254)
    return dense, cats


def run(steps=SEQ_STEPS, lr_sample=400_000):
    prep, data = load_data(steps)
    cat_cols = prep.static_cat
    (dtr, Xtr, ytr), (dva, Xva, yva), (dte, Xte, yte) = data["train"], data["val"], data["test"]
    Dtr, Ctr = flat(Xtr, cat_cols)
    Dva, Cva = flat(Xva, cat_cols)
    Dte, Cte = flat(Xte, cat_cols)
    y_min_te = dte["DEP_DELAY_MIN"].to_numpy()
    results = []

    def record(name, p_va, p_te, m_te, t):
        thr = best_threshold(yva["delay_prob"], p_va)
        m = all_metrics(yte["delay_prob"], p_te, y_min_te, m_te, thr)
        m.update({"model": name, "kind": "baseline", "seq_steps": steps, "train_time_s": t,
                  "n_train": len(dtr)})
        results.append(m)
        print(f"{name:>22}: PR-AUC={m['cls_pr_auc']:.3f} ROC-AUC={m['cls_roc_auc']:.3f} "
              f"F1={m['cls_f1']:.3f} MAE={m['reg_mae_min']:.2f} R2={m['reg_r2']:.3f}  ({t:.0f}s)")

    # --- Naive
    rate = ytr["delay_prob"].mean()
    med = float(np.minimum(dtr["DEP_DELAY_MIN"], 600).mean())  # константа = среднее train
    rng = np.random.default_rng(SEED)  # крошечный шум, чтобы ROC/PR были определены
    record("Naive (константа)", rate + rng.normal(0, 1e-6, len(dva)),
           rate + rng.normal(0, 1e-6, len(dte)), np.full(len(dte), med), 0.0)

    # --- Логистическая регрессия + Ridge (one-hot категорий)
    t0 = time.time()
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    idx = rng.choice(len(Dtr), size=min(lr_sample, len(Dtr)), replace=False)
    to_sp = lambda D, C: sparse.hstack([sparse.csr_matrix(D), ohe.transform(C)]).tocsr()  # noqa: E731
    ohe.fit(Ctr[idx])
    Str = to_sp(Dtr[idx], Ctr[idx])
    lr = LogisticRegression(max_iter=300, C=1.0, solver="lbfgs").fit(Str, ytr["delay_prob"][idx])
    rg = Ridge(alpha=1.0).fit(Str, ytr["delay_minutes"][idx])
    Sva, Ste = to_sp(Dva, Cva), to_sp(Dte, Cte)
    record("LogReg + Ridge", lr.predict_proba(Sva)[:, 1], lr.predict_proba(Ste)[:, 1],
           reg_to_minutes(rg.predict(Ste)), time.time() - t0)

    # --- Градиентный бустинг (категории — нативно)
    t0 = time.time()
    Htr, Hva, Hte = (np.hstack([D, C]) for D, C in ((Dtr, Ctr), (Dva, Cva), (Dte, Cte)))
    cat_mask = np.r_[np.zeros(Dtr.shape[1], bool), np.ones(Ctr.shape[1], bool)]
    kw = dict(max_iter=400, learning_rate=0.1, max_leaf_nodes=63, categorical_features=cat_mask,
              early_stopping=True, validation_fraction=0.1, random_state=SEED)
    hc = HistGradientBoostingClassifier(**kw).fit(Htr, ytr["delay_prob"])
    hr = HistGradientBoostingRegressor(loss="squared_error", **kw).fit(Htr, ytr["delay_minutes"])
    record("HistGradientBoosting", hc.predict_proba(Hva)[:, 1], hc.predict_proba(Hte)[:, 1],
           reg_to_minutes(hr.predict(Hte)), time.time() - t0)

    out = Path(RESULTS_DIR) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out / f"baselines_{steps}h.csv", index=False)
    (Path(MODELS_DIR) / "baselines").mkdir(parents=True, exist_ok=True)
    (Path(MODELS_DIR) / "baselines" / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    run()
