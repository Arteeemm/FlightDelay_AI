"""Подготовка входов для моделей: нормализация, словари категорий, сбор последовательностей.

Все статистики (среднее/СКО, словари категорий) считаются ТОЛЬКО по train-периоду и
сохраняются в preprocessor.json — тот же файл используется при прогнозе.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

# признаки с тяжёлым правым хвостом -> log1p перед стандартизацией
LOG_SEQ = {"precip_in", "dep_delay_mean", "arr_delay_mean", "dep_backlog", "gust_excess_kt"}
LOG_STATIC = {"prev_dep_delay", "prev_arr_delay", "prev_pending_min", "distance", "crs_elapsed"}
REG_CLIP = 600.0  # минуты; таргет регрессии обрезается сверху


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def load_processed(processed_dir):
    processed_dir = Path(processed_dir)
    grid = np.load(processed_dir / "grid.npz")["grid"]
    meta = json.loads((processed_dir / "grid_meta.json").read_text(encoding="utf-8"))
    flights = pd.read_parquet(processed_dir / "flights.parquet")
    return grid, meta, flights


class Preprocessor:
    def __init__(self, meta, state=None):
        self.meta = meta
        self.seq_features = meta["seq_features"]
        self.static_num = meta["static_num"]
        self.static_cat = meta["static_cat"]
        self.state = state or {}

    # ---------------------------------------------------------------- fit
    def fit(self, grid, flights):
        train_end_h = int((pd.Timestamp(self.meta["train_end"]) - pd.Timestamp(self.meta["grid_start"]))
                          / pd.Timedelta(hours=1))
        g = self._transform_grid_raw(grid[:, :train_end_h])
        self.state["seq_mean"] = g.reshape(-1, g.shape[-1]).mean(0).tolist()
        self.state["seq_std"] = (g.reshape(-1, g.shape[-1]).std(0) + 1e-6).tolist()
        tr = flights[flights["split"] == "train"]
        s = self._static_raw(tr)
        self.state["num_mean"] = s.mean(0).tolist()
        self.state["num_std"] = (s.std(0) + 1e-6).tolist()
        # словари категорий: 0 зарезервирован под «неизвестно» (OOV)
        # порядок — по убыванию частоты (код 1 = самая частая категория)
        self.state["vocab"] = {c: tr[c].astype(str).value_counts().index.tolist()
                               for c in self.static_cat}
        return self

    def save(self, path):
        Path(path).write_text(json.dumps({"meta": self.meta, "state": self.state}, ensure_ascii=False),
                              encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["meta"], d["state"])

    # ---------------------------------------------------------------- transform
    def _transform_grid_raw(self, grid):
        g = grid.astype(np.float32).copy()
        for i, name in enumerate(self.seq_features):
            if name in LOG_SEQ:
                g[..., i] = signed_log1p(g[..., i])
        return g

    def transform_grid(self, grid):
        g = self._transform_grid_raw(grid)
        return ((g - np.array(self.state["seq_mean"], np.float32))
                / np.array(self.state["seq_std"], np.float32)).astype(np.float32)

    def _static_raw(self, df):
        x = df[self.static_num].to_numpy(np.float32).copy()
        for i, name in enumerate(self.static_num):
            if name in LOG_STATIC:
                x[:, i] = signed_log1p(x[:, i])
        return x

    def transform_static(self, df):
        x = self._static_raw(df)
        return ((x - np.array(self.state["num_mean"], np.float32))
                / np.array(self.state["num_std"], np.float32)).astype(np.float32)

    def encode_cats(self, df):
        out = {}
        for c in self.static_cat:
            lut = {v: i + 1 for i, v in enumerate(self.state["vocab"][c])}
            out[c] = df[c].astype(str).map(lut).fillna(0).astype(np.int32).to_numpy()
        return out

    def vocab_sizes(self):
        return {c: len(v) + 1 for c, v in self.state["vocab"].items()}


def gather_sequences(grid_norm, origin_idx, end_idx, steps):
    """X_seq[i] = grid[origin_i, end_i-steps : end_i] -> (N, steps, F). Последний шаг — час,
    закончившийся к моменту прогноза; будущие часы не попадают по построению."""
    offs = np.arange(-steps, 0)
    return grid_norm[origin_idx[:, None], end_idx[:, None] + offs[None, :]]


def make_inputs(prep, grid_norm, df, steps):
    X = {"seq": gather_sequences(grid_norm, df["origin_idx"].to_numpy(),
                                 df["grid_end_idx"].to_numpy(), steps),
         "num": prep.transform_static(df)}
    X.update(prep.encode_cats(df))
    return X


def make_targets(df):
    y_cls = df["DEP_DEL15"].to_numpy(np.float32)
    # регрессия: задержка в ЧАСАХ (обрезка 600 мин). Huber(delta=1 ч) ≈ MSE для ошибок < 60 мин
    # -> прогноз близок к условному СРЕДНЕМУ (а не медиане, которая почти всегда = 0 мин)
    y_reg = np.minimum(df["DEP_DELAY_MIN"].to_numpy(np.float32), REG_CLIP) / 60.0
    return {"delay_prob": y_cls, "delay_minutes": y_reg}


def reg_to_minutes(pred_hours):
    return np.clip(pred_hours * 60.0, 0, REG_CLIP)
