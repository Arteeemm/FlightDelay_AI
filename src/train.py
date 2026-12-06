"""Обучение одной нейросетевой модели FlightDelay AI.

  python src/train.py --model lstm      # lstm | gru | cnn_lstm | dense
  python src/train.py --model gru --steps 6 --sample 0.3

Сохраняет в models/<name>/: model.keras (лучшие веса), history.csv, metrics.json,
а также графики обучения в results/plots/.
Один и тот же код вызывается из ноутбуков Colab (05–07).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, SEQ_STEPS  # noqa: E402
from features import (Preprocessor, load_processed, make_inputs, make_targets,  # noqa: E402
                      reg_to_minutes)
from metrics import all_metrics, best_threshold  # noqa: E402

SEED = 42


def load_data(steps, sample=1.0, processed_dir=PROCESSED_DIR, models_dir=MODELS_DIR):
    grid, meta, flights = load_processed(processed_dir)
    prep_path = Path(models_dir) / "preprocessor.json"
    if prep_path.exists():
        prep = Preprocessor.load(prep_path)
    else:
        prep = Preprocessor(meta).fit(grid, flights)
        Path(models_dir).mkdir(parents=True, exist_ok=True)
        prep.save(prep_path)
    grid_norm = prep.transform_grid(grid)
    data = {}
    for split in ("train", "val", "test"):
        df = flights[flights["split"] == split]
        if sample < 1.0 and split == "train":
            df = df.sample(frac=sample, random_state=SEED)
        df = df.sort_index()
        data[split] = (df, make_inputs(prep, grid_norm, df, steps), make_targets(df))
    return prep, data


def plot_history(hist, name, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, (key, title) in zip(ax, [("loss", "Общий loss"), ("delay_prob_pr_auc", "PR-AUC (классификация)"),
                                    ("delay_minutes_mae_h", "MAE, часы (регрессия)")]):
        a.plot(hist[key], label="train")
        a.plot(hist["val_" + key], label="val")
        a.set_title(f"{name}: {title}")
        a.set_xlabel("эпоха")
        a.legend()
        a.grid(alpha=.3)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}_training.png", dpi=120)
    plt.close(fig)


def train(kind, steps=SEQ_STEPS, epochs=30, batch=2048, sample=1.0, units=64, lr=1e-3,
          loss_weights=(1.0, 0.5), tag=None, data=None, prep=None, verbose=2):
    import tensorflow as tf
    from tensorflow import keras
    from models import build_model

    keras.utils.set_random_seed(SEED)
    name = tag or (kind if steps == SEQ_STEPS else f"{kind}_{steps}h")
    if data is None:
        prep, data = load_data(steps, sample)
    (dtr, Xtr, ytr), (dva, Xva, yva), (dte, Xte, yte) = data["train"], data["val"], data["test"]
    print(f"[{name}] train={len(dtr):,} val={len(dva):,} test={len(dte):,} seq={Xtr['seq'].shape}")

    model = build_model(kind, steps, Xtr["seq"].shape[-1], Xtr["num"].shape[-1], prep.vocab_sizes(),
                        units=units, lr=lr, loss_weights=loss_weights)
    out = Path(MODELS_DIR) / name
    out.mkdir(parents=True, exist_ok=True)
    cbs = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        keras.callbacks.ModelCheckpoint(str(out / "model.keras"), monitor="val_loss", save_best_only=True),
    ]
    t0 = time.time()
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch,
                  callbacks=cbs, verbose=verbose)
    train_time = time.time() - t0
    hist = pd.DataFrame(h.history)
    hist.to_csv(out / "history.csv", index_label="epoch")
    plot_history(hist, name, Path(RESULTS_DIR) / "plots")

    def predict(X):
        p, r = model.predict(X, batch_size=8192, verbose=0)
        return p.ravel(), reg_to_minutes(r.ravel())

    pva, mva = predict(Xva)
    thr = best_threshold(yva["delay_prob"], pva)
    t1 = time.time()
    pte, mte = predict(Xte)
    infer_ms = (time.time() - t1) / len(dte) * 1000
    m = all_metrics(yte["delay_prob"], pte, dte["DEP_DELAY_MIN"].to_numpy(), mte, thr)
    m.update({"model": name, "kind": kind, "seq_steps": steps, "epochs_run": len(hist),
              "train_time_s": train_time, "infer_ms_per_flight": infer_ms,
              "params": int(model.count_params()),
              "model_size_mb": (out / "model.keras").stat().st_size / 2**20,
              "n_train": len(dtr), "gpu": bool(tf.config.list_physical_devices("GPU"))})
    (out / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out / "test_predictions.npz", prob=pte, minutes=mte)
    print(json.dumps(m, indent=2, ensure_ascii=False))
    return model, m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["lstm", "gru", "cnn_lstm", "dense"])
    ap.add_argument("--steps", type=int, default=SEQ_STEPS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--sample", type=float, default=1.0)
    a = ap.parse_args()
    train(a.model, a.steps, a.epochs, a.batch, a.sample)
