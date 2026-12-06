"""Обучение моделей v2 (датасет 2022–2026, горизонт прогноза 1–6 ч).

  python src/train_v2.py --export                                 # 1 раз: parquet -> массивы .npy
  python src/train_v2.py --model gru
  python src/train_v2.py --model lstm --units 96 --sample 0.3     # быстрый эксперимент
  python src/train_v2.py --ensemble gru lstm cnn_lstm             # ансамбль обученных моделей

Датасет целиком хранится на ДИСКЕ, в оперативную память попадают только батчи:
  * --export один раз превращает flights.parquet в готовые массивы .npy (признаки уже
    нормализованы, категории закодированы, строки train заранее перемешаны);
  * при обучении массивы открываются через np.load(mmap_mode="r") — ОС подгружает с диска
    только те строки, которые запросил генератор;
  * генератор (keras.utils.PyDataset) берёт ПОДРЯД идущий блок строк (последовательное чтение
    диска), а окно 3 ч × 26 признаков собирает из почасовой сетки (~65 МБ, держится в ОЗУ).
Расход ОЗУ почти не зависит от размера датасета.

Сохраняет в models_v2/<name>/: model.keras, history.csv, metrics.json,
metrics_by_horizon.csv, test_predictions.npz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_DIR, ROOT  # noqa: E402
from features import Preprocessor, REG_CLIP, reg_to_minutes  # noqa: E402
from metrics import all_metrics, best_threshold  # noqa: E402

PROCESSED = DATA_DIR / "processed_v2"
ARRAYS = PROCESSED / "arrays"
MODELS = ROOT / "models_v2"
RESULTS = ROOT / "results" / "v2"
SEED = 42
STEPS = 3
HORIZON_BINS = [1, 2, 3, 4, 5, 6.01]
FIELDS = ["origin", "end", "num", "cats", "y_cls", "y_min", "horizon", "tail"]
# В живом табло борт (регистрация самолёта) за 1–6 ч до вылета часто ещё не назначен, а в BTS он
# известен всегда. Чтобы модель умела работать и без него, у этой доли рейсов информация о
# предыдущем рейсе борта скрывается, а признак tail_known = 0 говорит модели, что борт неизвестен.
P_TAIL_HIDDEN = 0.5
PREV_COLS = ["has_prev_leg", "prev_sched_turn_min", "prev_dep_known", "prev_dep_delay",
             "prev_arr_known", "prev_arr_delay", "prev_pending_min"]


# ============================================================================ данные
def export_arrays(processed=PROCESSED, arrays=ARRAYS, models_dir=MODELS):
    """parquet -> массивы .npy по выборкам (+ preprocessor.json по train). Делается один раз."""
    meta = json.loads((processed / "grid_meta.json").read_text(encoding="utf-8"))
    cols = (["origin_idx", "grid_end_idx", "split", "horizon_h", "DEP_DEL15", "DEP_DELAY_MIN"]
            + meta["static_num"] + meta["static_cat"])
    flights = pd.read_parquet(processed / "flights.parquet", columns=list(dict.fromkeys(cols)))
    hide = np.random.default_rng(SEED + 1).random(len(flights)) < P_TAIL_HIDDEN
    flights.loc[hide, PREV_COLS] = 0.0
    flights["tail_known"] = (~hide).astype(np.float32)
    meta["static_num"] = meta["static_num"] + ["tail_known"]
    grid = np.load(processed / "grid.npz")["grid"]
    prep = Preprocessor(meta).fit(grid, flights)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    prep.save(Path(models_dir) / "preprocessor.json")
    arrays.mkdir(parents=True, exist_ok=True)
    np.save(arrays / "grid_norm.npy", prep.transform_grid(grid))
    del grid
    for split in ("train", "val", "test"):
        idx = np.flatnonzero((flights["split"] == split).to_numpy())
        if split == "train":   # перемешиваем один раз: подряд идущие строки = случайная выборка
            np.random.default_rng(SEED).shuffle(idx)
        for k in range(0, len(idx), 2_000_000):   # частями, чтобы не держать всё в ОЗУ дважды
            df = flights.iloc[idx[k:k + 2_000_000]]
            part = {"origin": df["origin_idx"].to_numpy(np.int32),
                    "end": df["grid_end_idx"].to_numpy(np.int32),
                    "num": prep.transform_static(df),
                    "cats": np.stack(list(prep.encode_cats(df).values()), axis=1).astype(np.int32),
                    "y_cls": df["DEP_DEL15"].to_numpy(np.float32),
                    "y_min": df["DEP_DELAY_MIN"].to_numpy(np.float32),
                    "horizon": df["horizon_h"].to_numpy(np.float32),
                    "tail": df["tail_known"].to_numpy(np.float32)}
            for name, arr in part.items():
                path = arrays / f"{split}_{name}.npy"
                if k == 0:
                    mm = np.lib.format.open_memmap(path, "w+", arr.dtype, (len(idx),) + arr.shape[1:])
                else:
                    mm = np.load(path, mmap_mode="r+")
                mm[k:k + len(arr)] = arr
                mm.flush()
                del mm
        print(f"{split}: {len(idx):,} строк -> {arrays}", flush=True)
    (arrays / "info.json").write_text(json.dumps({"cat_names": meta["static_cat"]}, ensure_ascii=False),
                                      encoding="utf-8")


class Data:
    """Массивы выборок, открытые с диска через memmap (в ОЗУ — только сетка и текущие батчи)."""

    def __init__(self, arrays=ARRAYS, models_dir=MODELS, sample=1.0):
        arrays = Path(arrays)
        self.prep = Preprocessor.load(Path(models_dir) / "preprocessor.json")
        self.grid = np.load(arrays / "grid_norm.npy")
        self.cat_names = json.loads((arrays / "info.json").read_text(encoding="utf-8"))["cat_names"]
        self.splits = {}
        for split in ("train", "val", "test"):
            s = {f: np.load(arrays / f"{split}_{f}.npy", mmap_mode="r") for f in FIELDS}
            if split == "train" and sample < 1.0:   # строки train перемешаны -> префикс = случайная выборка
                n = int(len(s["y_cls"]) * sample)
                s = {f: v[:n] for f, v in s.items()}
            self.splits[split] = s
            print(f"{split}: {len(s['y_cls']):,} рейсов (на диске, memmap)", flush=True)

    def labels(self, split, field):
        return np.asarray(self.splits[split][field])


def make_pydataset(data, split, steps, batch, shuffle):
    from tensorflow import keras
    s = data.splits[split]
    offs = np.arange(-steps, 0, dtype=np.int32)

    class Windows(keras.utils.PyDataset):
        def __init__(self):
            super().__init__(workers=4, use_multiprocessing=False, max_queue_size=16)
            self.n = len(s["y_cls"])
            self.order = np.arange(len(self))
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(self.n / batch))

        def on_epoch_end(self):
            if shuffle:                      # перемешиваем порядок батчей (строки уже перемешаны)
                np.random.default_rng().shuffle(self.order)

        def __getitem__(self, i):
            b = self.order[i]
            sl = slice(b * batch, min((b + 1) * batch, self.n))   # подряд идущие строки -> быстрое чтение
            origin, end = np.asarray(s["origin"][sl]), np.asarray(s["end"][sl])
            cats = np.asarray(s["cats"][sl])
            x = {"seq": data.grid[origin[:, None], end[:, None] + offs[None, :]],
                 "num": np.asarray(s["num"][sl])}
            x.update({c: cats[:, j] for j, c in enumerate(data.cat_names)})
            y = {"delay_prob": np.asarray(s["y_cls"][sl]),
                 "delay_minutes": np.minimum(np.asarray(s["y_min"][sl]), REG_CLIP) / 60.0}
            return x, y

    return Windows()


def metrics_by_horizon(y_cls, prob, y_min, pred_min, horizon, thr):
    rows = []
    for lo, hi in zip(HORIZON_BINS[:-1], HORIZON_BINS[1:]):
        m = (horizon >= lo) & (horizon < hi)
        r = all_metrics(y_cls[m], prob[m], y_min[m], pred_min[m], thr)
        rows.append({"horizon": f"{lo:.0f}–{min(hi, 6):.0f} ч", "n": int(m.sum()), **r})
    return pd.DataFrame(rows)


def evaluate(name, data, predict_fn, out_dir, extra=None):
    """Порог по F1 на val, метрики на test (в целом и по горизонтам)."""
    pva, _ = predict_fn("val")
    thr = best_threshold(data.labels("val", "y_cls"), pva)
    t1 = time.time()
    pte, mte = predict_fn("test")
    infer_ms = (time.time() - t1) / len(pte) * 1000
    te = {f: data.labels("test", f) for f in ("y_cls", "y_min", "horizon", "tail")}
    m = all_metrics(te["y_cls"], pte, te["y_min"], mte, thr)
    m.update({"model": name, "infer_ms_per_flight": infer_ms, **(extra or {})})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    bh = metrics_by_horizon(te["y_cls"], pte, te["y_min"], mte, te["horizon"], thr)
    bh.to_csv(out_dir / "metrics_by_horizon.csv", index=False)
    bt = pd.DataFrame([{"tail_known": int(k), "n": int((te["tail"] == k).sum()),
                        **all_metrics(te["y_cls"][te["tail"] == k], pte[te["tail"] == k],
                                      te["y_min"][te["tail"] == k], mte[te["tail"] == k], thr)}
                       for k in (1, 0)])
    bt.to_csv(out_dir / "metrics_by_tail.csv", index=False)
    print(bt[["tail_known", "n", "cls_pr_auc", "cls_roc_auc", "reg_mae_min"]].to_string(index=False))
    np.savez_compressed(out_dir / "test_predictions.npz", prob=pte, minutes=mte)
    print(json.dumps({k: m[k] for k in ["cls_pr_auc", "cls_roc_auc", "cls_f1", "reg_mae_min", "reg_r2"]},
                     indent=2))
    print(bh[["horizon", "n", "cls_pr_auc", "cls_roc_auc", "reg_mae_min"]].to_string(index=False))
    return m


# ============================================================================ обучение
def train(kind, data, steps=STEPS, epochs=20, batch=4096, units=64, dropout=0.2, lr=2e-3,
          loss_weights=(1.0, 0.5), tag=None, verbose=2):
    import tensorflow as tf
    from tensorflow import keras
    from models import build_model

    keras.utils.set_random_seed(SEED)
    name = tag or kind
    out = MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    tr = make_pydataset(data, "train", steps, batch, shuffle=True)
    va = make_pydataset(data, "val", steps, batch * 2, shuffle=False)
    model = build_model(kind, steps, data.grid.shape[-1], data.splits["train"]["num"].shape[1],
                        data.prep.vocab_sizes(), units=units, dropout=dropout, lr=lr,
                        loss_weights=loss_weights)
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5),
           keras.callbacks.ModelCheckpoint(str(out / "model.keras"), monitor="val_loss", save_best_only=True)]
    t0 = time.time()
    h = model.fit(tr, validation_data=va, epochs=epochs, callbacks=cbs, verbose=verbose)
    train_time = time.time() - t0
    hist = pd.DataFrame(h.history)
    hist.to_csv(out / "history.csv", index_label="epoch")
    _plot_history(hist, name)

    def predict(split):
        p, r = model.predict(make_pydataset(data, split, steps, 16384, shuffle=False), verbose=0)
        return p.ravel(), reg_to_minutes(r.ravel())

    return evaluate(name, data, predict, out, {
        "kind": kind, "seq_steps": steps, "units": units, "epochs_run": len(hist),
        "train_time_s": train_time, "params": int(model.count_params()),
        "model_size_mb": (out / "model.keras").stat().st_size / 2**20,
        "n_train": len(data.splits["train"]["y_cls"]),
        "gpu": bool(tf.config.list_physical_devices("GPU"))})


def ensemble(names, data, tag="ensemble"):
    """Среднее вероятностей и минут нескольких обученных моделей."""
    from tensorflow import keras
    models = {n: keras.models.load_model(MODELS / n / "model.keras", compile=False) for n in names}

    def predict(split):
        ps, ms = [], []
        for n, mdl in models.items():
            steps = int(mdl.inputs[0].shape[1])
            p, r = mdl.predict(make_pydataset(data, split, steps, 16384, shuffle=False), verbose=0)
            ps.append(p.ravel())
            ms.append(reg_to_minutes(r.ravel()))
        return np.mean(ps, 0), np.mean(ms, 0)

    return evaluate(tag, data, predict, MODELS / tag, {"kind": "ensemble", "members": names})


def _tabular(data, split, rows=None):
    """Плоская матрица для бустинга: окно (3 ч × 26, развёрнуто) + числовые + коды категорий."""
    s = data.splits[split]
    sl = slice(None) if rows is None else slice(0, rows)
    o, e = np.asarray(s["origin"][sl]), np.asarray(s["end"][sl])
    seq = data.grid[o[:, None], e[:, None] + np.arange(-STEPS, 0)[None, :]].reshape(len(o), -1)
    cats = np.minimum(np.asarray(s["cats"][sl]), 254)       # лимит категорий HistGB = 255
    return np.hstack([seq, np.asarray(s["num"][sl]), cats]), seq.shape[1] + s["num"].shape[1]


def baselines(data, n_train=1_000_000):
    """HistGradientBoosting на той же информации (train — первые n_train перемешанных строк)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    Xtr, n_num = _tabular(data, "train", n_train)
    ytr_c = data.labels("train", "y_cls")[:len(Xtr)]
    ytr_m = np.minimum(data.labels("train", "y_min")[:len(Xtr)], REG_CLIP)
    cat_mask = np.arange(Xtr.shape[1]) >= n_num
    t0 = time.time()
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, categorical_features=cat_mask,
                                         early_stopping=True, random_state=SEED).fit(Xtr, ytr_c)
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, categorical_features=cat_mask,
                                        early_stopping=True, random_state=SEED).fit(Xtr, ytr_m)
    train_time = time.time() - t0

    def predict(split):
        X, _ = _tabular(data, split)
        return clf.predict_proba(X)[:, 1], np.clip(reg.predict(X), 0, REG_CLIP)

    m = evaluate("HistGradientBoosting", data, predict, MODELS / "baseline_histgb",
                 {"kind": "baseline", "train_time_s": train_time, "n_train": len(Xtr)})
    return m


def _plot_history(hist, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, (key, title) in zip(ax, [("loss", "Общий loss"), ("delay_prob_pr_auc", "PR-AUC"),
                                    ("delay_minutes_mae_h", "MAE, часы")]):
        a.plot(hist[key], label="train")
        a.plot(hist["val_" + key], label="val")
        a.set_title(f"{name}: {title}")
        a.set_xlabel("эпоха")
        a.legend()
        a.grid(alpha=.3)
    fig.tight_layout()
    (RESULTS / "plots").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "plots" / f"{name}_training.png", dpi=120)
    plt.close(fig)


def comparison_table():
    rows = []
    for p in sorted(MODELS.glob("*/metrics.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    base = RESULTS / "metrics" / "baselines.csv"
    df = pd.DataFrame(rows)
    if base.exists():
        df = pd.concat([df, pd.read_csv(base)], ignore_index=True)
    df = df.sort_values("cls_pr_auc", ascending=False)
    (RESULTS / "metrics").mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "metrics" / "comparison.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "gru", "cnn_lstm", "dense"])
    ap.add_argument("--ensemble", nargs="+")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--units", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--sample", type=float, default=1.0)
    ap.add_argument("--tag")
    ap.add_argument("--export", action="store_true", help="parquet -> массивы .npy (один раз)")
    ap.add_argument("--arrays", default=str(ARRAYS), help="папка с массивами .npy")
    a = ap.parse_args()
    if a.export:
        export_arrays()
        sys.exit(0)
    d = Data(arrays=a.arrays, sample=a.sample)
    if a.ensemble:
        ensemble(a.ensemble, d)
    else:
        train(a.model, d, a.steps, a.epochs, a.batch, a.units, lr=a.lr, tag=a.tag)
    print(comparison_table()[["model", "cls_pr_auc", "cls_roc_auc", "cls_f1", "reg_mae_min"]].to_string(index=False))
