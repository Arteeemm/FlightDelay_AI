"""Датасет FlightDelay AI v2: 2022-01 … 2026-09, прогноз на любом горизонте 1–6 ч.

Отличия от v1 (src/build_dataset.py, 2023 год, горизонт ровно 3 ч):
  * период 5 лет -> модель видит все сезоны, тест — самые свежие месяцы (2026);
  * у каждого рейса свой случайный горизонт прогноза h ∈ [1, 6] ч: cutoff = вылет − h.
    Горизонт подаётся модели как признак -> одна модель годится для живого табло,
    где до вылета у разных рейсов разное время;
  * новые признаки: задержки СВОЕЙ авиакомпании в аэропорту вылета за 3 часа до cutoff,
    месяц (теперь встречается в train), минуты от конца последнего часа окна до cutoff.

Разбиение: train 2022-01 – 2025-06, val 2025-07 – 2025-12, test 2026-01 – 2026-09.
Результат: data/processed_v2/{grid.npz, grid_meta.json, flights.parquet}

Запуск:  python src/build_dataset_v2.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

sys.path.insert(0, str(Path(__file__).parent))
from config import AIRPORTS, BTS_DIR, DATA_DIR, DELAY_THRESHOLD, IEM_DIR  # noqa: E402
import build_dataset as v1  # noqa: E402  (погода и часть логики — общие)

import os
# для быстрой проверки можно сузить период: FD_START=2022-01 FD_END=2022-03 python src/build_dataset_v2.py
START, END = os.environ.get("FD_START", "2022-01"), os.environ.get("FD_END", "2026-09")
TRAIN_END, VAL_END = os.environ.get("FD_TRAIN_END", "2025-07-01"), os.environ.get("FD_VAL_END", "2026-01-01")
H_MIN, H_MAX = 60, 360            # горизонт прогноза, минуты
SEQ_STEPS_STORED = 6
CARRIER_WIN = 3                   # часов истории для признаков авиакомпании
OUT_DIR = Path(os.environ.get("FD_OUT", DATA_DIR / "processed_v2"))
SEED = 42

AIRPORT_LIST = list(AIRPORTS)
CODE = {a: i for i, a in enumerate(AIRPORT_LIST)}
GRID_START = pd.Timestamp(START) - pd.Timedelta(days=1)
GRID_END = (pd.Period(END, "M") + 1).to_timestamp() + pd.Timedelta(days=2)
N_HOURS = int((GRID_END - GRID_START) / pd.Timedelta(hours=1))

STATIC_NUM = v1.STATIC_NUM + [
    "horizon_h",                 # за сколько часов до вылета делается прогноз
    "cutoff_min_in_hour",        # сколько минут прошло после конца последнего часа окна
    "carrier_dep_cnt_3h",        # вылеты этой авиакомпании из аэропорта за 3 ч до cutoff
    "carrier_del15_share_3h",    # доля из них с задержкой >= 15 мин
    "carrier_delay_mean_3h",     # средняя задержка
]
STATIC_CAT = v1.STATIC_CAT + ["month"]


def hour_index(ts):
    return ((ts - GRID_START) // pd.Timedelta(hours=1)).to_numpy()


# ----------------------------------------------------------------------------- загрузка
def months():
    return [(p.year, p.month) for p in pd.period_range(START, END, freq="M")]


def load_months(ym_list):
    files = [BTS_DIR / f"bts_{y}_{m:02d}.parquet" for y, m in ym_list]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"нет файлов BTS: {missing[:5]}… — запустите download_data.py")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline",
                                    "Origin", "Dest", "CRSDepTime"])
    date = pd.to_datetime(df["FlightDate"])
    df["sched_dep"] = date + v1.hhmm_to_td(df["CRSDepTime"])
    arr = date + v1.hhmm_to_td(df["CRSArrTime"])
    arr = arr.where(arr >= df["sched_dep"] - pd.Timedelta(hours=4), arr + pd.Timedelta(days=1))
    df["sched_arr"] = arr
    df["actual_dep"] = df["sched_dep"] + pd.to_timedelta(df["DepDelay"], unit="m")
    df["actual_arr"] = df["sched_arr"] + pd.to_timedelta(df["ArrDelay"], unit="m")
    df.loc[df["Cancelled"] == 1, ["actual_dep", "actual_arr"]] = pd.NaT
    for c in ["Origin", "Dest", "Reporting_Airline", "Tail_Number"]:
        df[c] = df[c].astype("category")
    df = df.drop(columns=["CRSDepTime", "CRSArrTime", "DepTime", "ArrTime", "DayofMonth"], errors="ignore")
    return df


# ----------------------------------------------------------------------------- сетки
def add_traffic(out, df):
    """Добавляет вклад рейсов df в сетку загруженности out [A, H, 8] (как в v1)."""
    def count(a_idx, h_idx, k, weights=None):
        ok = (a_idx >= 0) & (h_idx >= 0) & (h_idx < N_HOURS)
        np.add.at(out[:, :, k], (a_idx[ok], h_idx[ok]), 1 if weights is None else weights[ok])

    o_idx = df["Origin"].map(CODE).astype(float).fillna(-1).astype(int).to_numpy()
    d_idx = df["Dest"].map(CODE).astype(float).fillna(-1).astype(int).to_numpy()
    count(o_idx, hour_index(df["sched_dep"]), 0)
    count(d_idx, hour_index(df["sched_arr"]), 1)
    dep_ok = df["actual_dep"].notna().to_numpy()
    h_dep = np.where(dep_ok, hour_index(df["actual_dep"].fillna(GRID_START)), -1)
    dd = df["DepDelay"].fillna(0).to_numpy(np.float32)
    count(np.where(dep_ok, o_idx, -1), h_dep, 2)
    count(np.where(dep_ok & (dd >= DELAY_THRESHOLD), o_idx, -1), h_dep, 3)
    count(np.where(dep_ok, o_idx, -1), h_dep, 4, weights=dd)          # пока сумма
    arr_ok = df["actual_arr"].notna().to_numpy()
    h_arr = np.where(arr_ok, hour_index(df["actual_arr"].fillna(GRID_START)), -1)
    ad = df["ArrDelay"].fillna(0).to_numpy(np.float32)
    count(np.where(arr_ok, d_idx, -1), h_arr, 5)
    count(np.where(arr_ok, d_idx, -1), h_arr, 6, weights=ad)          # пока сумма
    start = hour_index(df["sched_dep"])
    end = hour_index(df["actual_dep"].fillna(df["sched_dep"] + pd.Timedelta(hours=6)))
    ok = (o_idx >= 0) & (end > start)
    diff = np.zeros((len(AIRPORT_LIST), N_HOURS + 1), dtype=np.float32)
    np.add.at(diff, (o_idx[ok], np.clip(start[ok], 0, N_HOURS)), 1)
    np.add.at(diff, (o_idx[ok], np.clip(end[ok], 0, N_HOURS)), -1)
    out[:, :, 7] += np.cumsum(diff, axis=1)[:, :N_HOURS]


def finalize_traffic(out):
    for s, c in ((4, 2), (6, 5)):
        out[:, :, s] = np.divide(out[:, :, s], out[:, :, c], out=np.zeros_like(out[:, :, s]),
                                 where=out[:, :, c] > 0)


def add_carrier(cgrid, df, carriers):
    """cgrid [A, C, H, 3]: вылеты авиакомпании, из них >=15 мин, сумма задержек — по часу вылета."""
    o_idx = df["Origin"].map(CODE).astype(float).fillna(-1).astype(int).to_numpy()
    c_idx = df["Reporting_Airline"].astype(str).map(carriers).fillna(-1).astype(int).to_numpy()
    ok = df["actual_dep"].notna().to_numpy() & (o_idx >= 0) & (c_idx >= 0)
    h = np.where(ok, hour_index(df["actual_dep"].fillna(GRID_START)), -1)
    ok &= (h >= 0) & (h < N_HOURS)
    dd = df["DepDelay"].fillna(0).to_numpy(np.float32)
    idx = (o_idx[ok], c_idx[ok], h[ok])
    np.add.at(cgrid[..., 0], idx, 1)
    np.add.at(cgrid[..., 1], idx, (dd[ok] >= DELAY_THRESHOLD).astype(np.float32))
    np.add.at(cgrid[..., 2], idx, dd[ok])


def build_weather():
    """Погода по аэропортам на всю сетку; IEM-файлы по годам перекрываются на 2 дня."""
    A = len(AIRPORT_LIST)
    out = np.zeros((A, N_HOURS, len(v1.WEATHER_FEATURES)), dtype=np.float32)
    years = range(GRID_START.year, GRID_END.year + 1)
    for a, (st, tz) in enumerate(AIRPORTS.items()):
        parts = [pd.read_csv(IEM_DIR / f"{st}_{y}.csv", low_memory=False)
                 for y in years if (IEM_DIR / f"{st}_{y}.csv").exists()]
        w = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["valid"]).sort_values("valid")
        out[a] = v1.weather_from_metar(w, tz, GRID_START, N_HOURS)
        stale = out[a, :, v1.WEATHER_FEATURES.index("wx_stale")]
        print(f"  {st}: {len(w):,} METAR, пропущенных часов {stale.mean():.1%}", flush=True)
    return out


# ----------------------------------------------------------------------------- рейсы
def build_flights_chunk(df, traffic, cgrid, carriers, lo, hi, holidays, rng):
    """Примеры для вылетов с sched_dep в [lo, hi). df содержит и соседние дни (для цепочек бортов)."""
    t = df[df["Tail_Number"].notna()]
    t = t[t["Tail_Number"].astype(str).str.len() > 2].sort_values(["Tail_Number", "sched_dep"])
    tail = t["Tail_Number"].astype(str)
    same = tail.eq(tail.shift())
    prev = t.shift()
    # ВАЖНО (исправление ошибки v1): время вылета предыдущего рейса в BTS записано в часовом
    # поясе ЕГО аэропорта вылета, а cutoff — в поясе нашего аэропорта. Переводим вылет
    # предыдущего рейса в местное время нашего аэропорта (= его аэропорта прилёта):
    # вылет_здесь = плановый прилёт_здесь − плановое время в пути (+ задержка вылета).
    block = pd.to_timedelta(prev["CRSElapsedTime"].fillna(prev["Distance"] / 8 + 30), unit="m")
    prev_sched_dep_here = prev["sched_arr"] - block
    prev_actual_dep_here = prev_sched_dep_here + pd.to_timedelta(prev["DepDelay"], unit="m")
    prev_actual_dep_here = prev_actual_dep_here.where(prev["actual_dep"].notna())
    link = pd.DataFrame({
        "prev_ok": same & prev["Dest"].astype(str).eq(t["Origin"].astype(str))
                   & ((t["sched_dep"] - prev_sched_dep_here) < pd.Timedelta(hours=18)),
        "prev_sched_dep": prev_sched_dep_here, "prev_sched_arr": prev["sched_arr"],
        "prev_actual_dep": prev_actual_dep_here, "prev_actual_arr": prev["actual_arr"],
        "prev_DepDelay": prev["DepDelay"], "prev_ArrDelay": prev["ArrDelay"],
    }, index=t.index)

    f = df[(df["sched_dep"] >= lo) & (df["sched_dep"] < hi) & df["Origin"].isin(AIRPORT_LIST)
           & (df["Cancelled"] == 0) & df["DepDelay"].notna()].copy()
    f = f.join(link)
    f["prev_ok"] = f["prev_ok"].astype("boolean").fillna(False).astype(bool)

    # --- горизонт и момент прогноза
    h_min = rng.uniform(H_MIN, H_MAX, len(f)).round()
    cutoff = f["sched_dep"] - pd.to_timedelta(h_min, unit="m")
    f["cutoff"] = cutoff
    f["horizon_h"] = h_min / 60
    f["grid_end_idx"] = hour_index(cutoff)
    f["cutoff_min_in_hour"] = cutoff.dt.minute.to_numpy().astype(np.float32)
    f["origin_idx"] = f["Origin"].astype(str).map(CODE).astype(int)

    # --- календарь
    hour = f["sched_dep"].dt.hour + f["sched_dep"].dt.minute / 60
    f["dep_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["dep_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    d = f["sched_dep"].dt.normalize().to_numpy()
    dist = np.min(np.abs(d[:, None] - holidays[None, :]), axis=1) / np.timedelta64(1, "D")
    f["days_to_holiday"] = np.minimum(dist, 14)
    f["distance"] = f["Distance"]
    f["crs_elapsed"] = f["CRSElapsedTime"].fillna(f["Distance"] / 8 + 30)

    # --- расписание
    oi = f["origin_idx"].to_numpy()
    f["origin_sched_dep_same_hour"] = traffic[oi, np.clip(hour_index(f["sched_dep"]), 0, N_HOURS - 1), 0]
    d_idx = f["Dest"].astype(str).map(CODE).astype(float).fillna(-1).astype(int).to_numpy()
    h_arr = np.clip(hour_index(f["sched_arr"]), 0, N_HOURS - 1)
    f["dest_sched_arr_same_hour"] = np.where(d_idx >= 0, traffic[np.maximum(d_idx, 0), h_arr, 1], -1)

    # --- предыдущий рейс борта: только то, что известно к cutoff
    p = f["prev_ok"]
    f["has_prev_leg"] = p.astype(float)
    f["prev_sched_turn_min"] = np.where(
        p, (f["sched_dep"] - f["prev_sched_arr"]).dt.total_seconds() / 60, 0).clip(-60, 18 * 60)
    dep_known = p & f["prev_actual_dep"].notna() & (f["prev_actual_dep"] < cutoff)
    arr_known = p & f["prev_actual_arr"].notna() & (f["prev_actual_arr"] < cutoff)
    f["prev_dep_known"] = dep_known.astype(float)
    f["prev_dep_delay"] = np.where(dep_known, f["prev_DepDelay"], 0)
    f["prev_arr_known"] = arr_known.astype(float)
    f["prev_arr_delay"] = np.where(arr_known, f["prev_ArrDelay"], 0)
    pending = p & ~dep_known & (f["prev_sched_dep"] < cutoff)
    f["prev_pending_min"] = np.where(pending, (cutoff - f["prev_sched_dep"]).dt.total_seconds() / 60, 0)

    # --- авиакомпания в аэропорту вылета: CARRIER_WIN завершённых часов до cutoff
    ci = f["Reporting_Airline"].astype(str).map(carriers).astype(float).fillna(-1).astype(int).to_numpy()
    end = f["grid_end_idx"].to_numpy()
    acc = np.zeros((len(f), 3), np.float32)
    okc = ci >= 0
    for k in range(1, CARRIER_WIN + 1):
        hh = np.clip(end - k, 0, N_HOURS - 1)
        acc[okc] += cgrid[oi[okc], ci[okc], hh[okc]]
    n = acc[:, 0]
    f["carrier_dep_cnt_3h"] = n
    f["carrier_del15_share_3h"] = np.divide(acc[:, 1], n, out=np.zeros_like(n), where=n > 0)
    f["carrier_delay_mean_3h"] = np.divide(acc[:, 2], n, out=np.zeros_like(n), where=n > 0)

    # --- категориальные и цели
    f["carrier"] = f["Reporting_Airline"].astype(str)
    f["origin"] = f["Origin"].astype(str)
    f["dest"] = f["Dest"].astype(str)
    f["day_of_week"] = f["DayOfWeek"].astype(int)
    f["month"] = f["sched_dep"].dt.month.astype(int)
    f["dep_hour"] = f["sched_dep"].dt.hour.astype(int)
    f["DEP_DEL15"] = (f["DepDelay"] >= DELAY_THRESHOLD).astype(np.int8)
    f["DEP_DELAY_MIN"] = f["DepDelayMinutes"].astype(np.float32)
    f["split"] = np.where(f["sched_dep"] < TRAIN_END, "train",
                          np.where(f["sched_dep"] < VAL_END, "val", "test"))
    keep = (["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Tail_Number",
             "sched_dep", "cutoff", "origin_idx", "grid_end_idx", "split"]
            + STATIC_CAT + STATIC_NUM + ["DepDelay", "DEP_DEL15", "DEP_DELAY_MIN"])
    f = f[keep].reset_index(drop=True)
    for c in ["Reporting_Airline", "Tail_Number"]:
        f[c] = f[c].astype(str)
    for c in STATIC_NUM:
        f[c] = f[c].astype(np.float32)
    return f


def write_live_tables(flights, traffic):
    """Небольшие справочники для живого режима (src/live.py):
    * типичная загрузка прилётов аэропорта по (день недели, час) за последние 26 недель —
      для признака dest_sched_arr_same_hour, когда табло аэропорта назначения не запрашивается;
    * медианная дистанция маршрута — запасной вариант, если в ответе API нет координат."""
    hours = pd.date_range(GRID_START, periods=N_HOURS, freq="h")
    last = hours >= hours[-1] - pd.Timedelta(weeks=26)
    profile = {}
    for a, ap in enumerate(AIRPORT_LIST):
        s = pd.Series(traffic[a, last, 1], index=hours[last])
        s = s[s.index < pd.Timestamp(END) + pd.offsets.MonthEnd(0)]
        g = s.groupby([s.index.dayofweek + 1, s.index.hour]).mean()
        profile[ap] = {f"{d}_{h}": round(float(v), 2) for (d, h), v in g.items()}
    route = (flights.groupby(["origin", "dest"])["distance"].median()
             .reset_index().assign(k=lambda x: x["origin"] + "_" + x["dest"]).set_index("k")["distance"])
    (OUT_DIR / "live_tables.json").write_text(json.dumps(
        {"dest_arr_profile": profile, "route_distance": route.round(0).to_dict()}, ensure_ascii=False),
        encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ym = months()
    years = sorted({y for y, _ in ym})
    # авиакомпании: все, что встречаются в данных (порядок фиксирован)
    carriers = sorted({c for y, m in ym for c in
                       pd.read_parquet(BTS_DIR / f"bts_{y}_{m:02d}.parquet",
                                       columns=["Reporting_Airline"])["Reporting_Airline"].astype(str).unique()})
    carriers = {c: i for i, c in enumerate(carriers)}
    print("Авиакомпании:", list(carriers))
    A = len(AIRPORT_LIST)
    traffic = np.zeros((A, N_HOURS, len(v1.TRAFFIC_FEATURES)), np.float32)
    cgrid = np.zeros((A, len(carriers), N_HOURS, 3), np.float32)

    # проход 1: сетки загруженности по месяцам (каждый рейс учитывается один раз)
    for y, m in ym:
        df = load_months([(y, m)])
        add_traffic(traffic, df)
        add_carrier(cgrid, df, carriers)
        print(f"  загруженность {y}-{m:02d}: {len(df):,} строк", flush=True)
    finalize_traffic(traffic)

    print("Погода METAR…", flush=True)
    weather = build_weather()
    grid = np.concatenate([weather, traffic], axis=2)
    np.savez_compressed(OUT_DIR / "grid.npz", grid=grid)
    meta = {"airports": AIRPORT_LIST, "grid_start": str(GRID_START), "n_hours": N_HOURS,
            "seq_features": v1.WEATHER_FEATURES + v1.TRAFFIC_FEATURES,
            "static_num": STATIC_NUM, "static_cat": STATIC_CAT, "horizon_min": [H_MIN, H_MAX],
            "seq_steps_stored": SEQ_STEPS_STORED, "train_end": TRAIN_END, "val_end": VAL_END,
            "period": [START, END], "carriers": list(carriers)}
    (OUT_DIR / "grid_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # проход 2: примеры по годам (+ соседние месяцы для цепочек бортов)
    holidays = USFederalHolidayCalendar().holidays(GRID_START - pd.Timedelta(days=31),
                                                   GRID_END + pd.Timedelta(days=31)).to_numpy()
    rng = np.random.default_rng(SEED)
    parts = []
    for y in years:
        ym_y = [(yy, mm) for yy, mm in ym if yy == y]
        lo = pd.Timestamp(year=y, month=ym_y[0][1], day=1)
        hi = (pd.Period(f"{y}-{ym_y[-1][1]:02d}", "M") + 1).to_timestamp()
        ctx = list(ym_y)
        prev_m = pd.Period(lo, "M") - 1
        if (prev_m.year, prev_m.month) in ym:
            ctx = [(prev_m.year, prev_m.month)] + ctx
        df = load_months(ctx)
        # первые сутки периода: окно сетки должно целиком лежать в данных
        lo_eff = max(lo, GRID_START + pd.Timedelta(days=1, hours=H_MAX / 60 + SEQ_STEPS_STORED))
        part = build_flights_chunk(df, traffic, cgrid, carriers, lo_eff, hi, holidays, rng)
        print(f"  рейсы {y}: {len(part):,}", flush=True)
        parts.append(part)
        del df
    flights = pd.concat(parts, ignore_index=True)
    flights.to_parquet(OUT_DIR / "flights.parquet", index=False)
    write_live_tables(flights, traffic)
    print(flights["split"].value_counts())
    print(flights.groupby("split")[["DEP_DEL15", "DEP_DELAY_MIN", "horizon_h"]].mean())
    print("Готово:", OUT_DIR)


if __name__ == "__main__":
    main()
