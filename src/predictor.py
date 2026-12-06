"""Движок прогноза FlightDelay AI: загрузка обученных моделей и прогноз для рейсов.

Используется графическим интерфейсом (app/app.py), но не зависит от него:

    from predictor import FlightDelayPredictor
    fp = FlightDelayPredictor()
    df = fp.flights_on("2023-12-22", "ATL")
    prob, minutes = fp.predict("gru", df)

Входы модели собираются так же, как при обучении (features.make_inputs): окно из
часов, полностью завершившихся к моменту прогноза cutoff = вылет − 3 ч, плюс
статические признаки рейса. Для режима «что если» можно подменить сырые значения
окна и статических признаков перед нормализацией.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from features import Preprocessor, load_processed, reg_to_minutes  # noqa: E402

MODEL_ORDER = ["gru", "lstm", "cnn_lstm", "dense", "gru_6h", "lstm_6h", "cnn_lstm_6h", "dense_6h"]
MODEL_TITLES = {"gru": "GRU", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM", "dense": "Dense (контроль)"}


def model_title(name):
    six = name.endswith("_6h")
    base = name[:-3] if six else name
    return MODEL_TITLES.get(base, base) + (" · окно 6 ч" if six else " · окно 3 ч")


class FlightDelayPredictor:
    def __init__(self, models_dir=MODELS_DIR, processed_dir=PROCESSED_DIR, results_dir=RESULTS_DIR):
        self.models_dir = Path(models_dir)
        self.results_dir = Path(results_dir)
        self.grid, self.meta, self.flights = load_processed(processed_dir)
        self.prep = Preprocessor.load(self.models_dir / "preprocessor.json")
        self.seq_features = self.meta["seq_features"]
        self.fi = {f: i for i, f in enumerate(self.seq_features)}
        self.grid_start = pd.Timestamp(self.meta["grid_start"])
        self._models = {}
        self._comparison = None

    # ------------------------------------------------------------------ модели
    def available_models(self):
        return [m for m in MODEL_ORDER if (self.models_dir / m / "model.keras").exists()]

    def model(self, name):
        if name not in self._models:
            from tensorflow import keras
            self._models[name] = keras.models.load_model(self.models_dir / name / "model.keras",
                                                         compile=False)
        return self._models[name]

    def steps(self, name):
        return int(self.model(name).inputs[0].shape[1])

    def comparison(self):
        if self._comparison is None:
            p = self.results_dir / "metrics" / "comparison.csv"
            self._comparison = pd.read_csv(p) if p.exists() else pd.DataFrame()
        return self._comparison

    def model_metrics(self, name):
        p = self.models_dir / name / "metrics.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        c = self.comparison()
        if len(c) and name in set(c["model"]):
            return c[c["model"] == name].iloc[0].to_dict()
        return {}

    def threshold(self, name):
        """Порог классификации, подобранный по F1 на валидации при обучении."""
        return float(self.model_metrics(name).get("cls_threshold", 0.5))

    # ------------------------------------------------------------------ данные
    def flights_on(self, date, origin=None):
        f = self.flights[self.flights["FlightDate"] == str(pd.Timestamp(date).date())]
        if origin:
            f = f[f["origin"] == origin]
        return f.sort_values("sched_dep")

    def hour_time(self, idx):
        """Начало часа с номером idx в сетке (местное время аэропорта)."""
        return self.grid_start + pd.Timedelta(hours=int(idx))

    def raw_window(self, df, steps):
        """Сырые (ненормализованные) значения окна: (N, steps, F)."""
        offs = np.arange(-steps, 0)
        o = df["origin_idx"].to_numpy(np.int64)[:, None]
        e = df["grid_end_idx"].to_numpy(np.int64)[:, None] + offs[None, :]
        return self.grid[o, e].astype(np.float32)

    def window_table(self, row, steps=3):
        """Окно одного рейса как таблица «час × признак» (сырые значения)."""
        w = self.raw_window(row.to_frame().T, steps)[0]
        end = int(row["grid_end_idx"])
        idx = [self.hour_time(end - steps + k) for k in range(steps)]
        return pd.DataFrame(w, columns=self.seq_features, index=idx)

    # ------------------------------------------------------------------ прогноз
    def make_inputs(self, df, steps, raw_window=None):
        if raw_window is None:
            raw_window = self.raw_window(df, steps)
        X = {"seq": self.prep.transform_grid(raw_window), "num": self.prep.transform_static(df)}
        X.update(self.prep.encode_cats(df))
        return X

    def predict(self, name, df, raw_window=None):
        """-> (вероятность задержки ≥ 15 мин, ожидаемая задержка в минутах), массивы длины N."""
        if len(df) == 0:
            return np.array([]), np.array([])
        X = self.make_inputs(df, self.steps(name), raw_window)
        model = self.model(name)
        if len(df) <= 4096:   # небольшие батчи: прямой вызов быстрее predict() и не вызывает retracing
            p, r = (np.asarray(t) for t in model(X, training=False))
        else:
            p, r = model.predict(X, batch_size=8192, verbose=0)
        return p.ravel(), reg_to_minutes(r.ravel())
