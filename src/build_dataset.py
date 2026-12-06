"""Сборка датасета FlightDelay AI из сырых BTS + IEM.

Результат (data/processed/):
  grid.npz          — почасовая сетка [аэропорт, час, признак] (погода METAR + загруженность)
  grid_meta.json    — названия признаков, порядок аэропортов, начало сетки
  flights.parquet   — один ряд = один вылет из 15 аэропортов: статические признаки,
                      индекс окна в сетке, цели DEP_DEL15 / DEP_DELAY_MIN, split

Ключевой принцип: для рейса с плановым вылетом T прогноз делается в момент
cutoff = T - 3 ч. Модель видит только:
  * часовые ячейки сетки, полностью закончившиеся к cutoff (окно до floor(cutoff));
  * расписание (оно известно заранее);
  * фактические события (вылеты/прилёты/задержки), произошедшие ДО cutoff.

Запуск:  python src/build_dataset.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

sys.path.insert(0, str(Path(__file__).parent))
from config import (AIRPORTS, BTS_DIR, DELAY_THRESHOLD, HORIZON_H, IEM_DIR,  # noqa: E402
                    PROCESSED_DIR, SEQ_STEPS_STORED, TRAIN_END, VAL_END, YEAR)

AIRPORT_LIST = list(AIRPORTS)
GRID_START = pd.Timestamp(f"{YEAR - 1}-12-31 00:00")
GRID_END = pd.Timestamp(f"{YEAR + 1}-01-02 00:00")
HOURS = pd.date_range(GRID_START, GRID_END, freq="h", inclusive="left")
N_HOURS = len(HOURS)


def hour_index(ts: pd.Series) -> np.ndarray:
    """Номер часовой ячейки сетки для локального времени (floor до часа)."""
    return ((ts - GRID_START) // pd.Timedelta(hours=1)).to_numpy()


def hhmm_to_td(x: pd.Series) -> pd.Series:
    x = x.fillna(0).astype(int)
    return pd.to_timedelta(x // 100 * 60 + x % 100, unit="m")  # 2400 -> +1 день, корректно


# ----------------------------------------------------------------------------- BTS
def load_bts() -> pd.DataFrame:
    files = sorted(BTS_DIR.glob(f"bts_{YEAR}_*.parquet"))
    if len(files) != 12:
        print(f"ВНИМАНИЕ: ожидалось 12 месяцев BTS, найдено {len(files)}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    n0 = len(df)
    df = df.drop_duplicates(subset=["FlightDate", "Reporting_Airline",
                                    "Flight_Number_Reporting_Airline", "Origin", "Dest", "CRSDepTime"])
    print(f"BTS: {n0:,} строк, после удаления дубликатов {len(df):,}")

    date = pd.to_datetime(df["FlightDate"])
    df["sched_dep"] = date + hhmm_to_td(df["CRSDepTime"])
    arr = date + hhmm_to_td(df["CRSArrTime"])
    # CRSArrTime — местное время пункта назначения; если раньше вылета > чем на 4 ч,
    # значит прилёт на следующие сутки (разница часовых поясов в США <= 3-6 ч).
    arr = arr.where(arr >= df["sched_dep"] - pd.Timedelta(hours=4), arr + pd.Timedelta(days=1))
    df["sched_arr"] = arr
    df["actual_dep"] = df["sched_dep"] + pd.to_timedelta(df["DepDelay"], unit="m")
    df["actual_arr"] = df["sched_arr"] + pd.to_timedelta(df["ArrDelay"], unit="m")
    cancelled = df["Cancelled"] == 1
    df.loc[cancelled, ["actual_dep", "actual_arr"]] = pd.NaT
    return df


# ----------------------------------------------------------------------------- загруженность
TRAFFIC_FEATURES = [
    "sched_dep_cnt",    # сколько вылетов было по расписанию в этот час (расписание известно)
    "sched_arr_cnt",    # сколько прилётов было по расписанию
    "dep_cnt",          # сколько фактически вылетело в этот час
    "dep_del15_cnt",    # из них с задержкой >= 15 мин
    "dep_delay_mean",   # средняя задержка вылетевших в этот час
    "arr_cnt",          # сколько фактически прилетело
    "arr_delay_mean",   # средняя задержка прилёта прилетевших
    "dep_backlog",      # на конец часа: рейсы с прошедшим плановым временем, ещё не вылетевшие
]


def build_traffic(df: pd.DataFrame) -> np.ndarray:
    A = len(AIRPORT_LIST)
    out = np.zeros((A, N_HOURS, len(TRAFFIC_FEATURES)), dtype=np.float32)

    def count(a_idx, h_idx, k, weights=None):
        ok = (a_idx >= 0) & (h_idx >= 0) & (h_idx < N_HOURS)
        np.add.at(out[:, :, k], (a_idx[ok], h_idx[ok]), 1 if weights is None else weights[ok])

    code = {a: i for i, a in enumerate(AIRPORT_LIST)}
    o_idx = df["Origin"].map(code).fillna(-1).astype(int).to_numpy()
    d_idx = df["Dest"].map(code).fillna(-1).astype(int).to_numpy()

    count(o_idx, hour_index(df["sched_dep"]), 0)
    count(d_idx, hour_index(df["sched_arr"]), 1)

    dep_ok = df["actual_dep"].notna().to_numpy()
    h_dep = np.where(dep_ok, hour_index(df["actual_dep"].fillna(GRID_START)), -1)
    dd = df["DepDelay"].fillna(0).to_numpy(np.float32)
    count(np.where(dep_ok, o_idx, -1), h_dep, 2)
    count(np.where(dep_ok & (dd >= DELAY_THRESHOLD), o_idx, -1), h_dep, 3)
    count(np.where(dep_ok, o_idx, -1), h_dep, 4, weights=dd)

    arr_ok = df["actual_arr"].notna().to_numpy()
    h_arr = np.where(arr_ok, hour_index(df["actual_arr"].fillna(GRID_START)), -1)
    ad = df["ArrDelay"].fillna(0).to_numpy(np.float32)
    count(np.where(arr_ok, d_idx, -1), h_arr, 5)
    count(np.where(arr_ok, d_idx, -1), h_arr, 6, weights=ad)

    # суммы -> средние
    for s, c in ((4, 2), (6, 5)):
        out[:, :, s] = np.divide(out[:, :, s], out[:, :, c], out=np.zeros_like(out[:, :, s]),
                                 where=out[:, :, c] > 0)

    # backlog на конец часа h: sched_dep < конец часа <= actual_dep (отменённые — пока не вылетели,
    # т.к. момент отмены неизвестен: для наблюдателя рейс просто «ещё не улетел»).
    # Вклад рейса: +1 на интервале часов [h(sched_dep), h(actual_dep)) -> разностный массив.
    start = hour_index(df["sched_dep"])
    end_ts = df["actual_dep"].fillna(df["sched_dep"] + pd.Timedelta(hours=6))
    end = hour_index(end_ts)
    ok = (o_idx >= 0) & (end > start)
    diff = np.zeros((A, N_HOURS + 1), dtype=np.float32)
    np.add.at(diff, (o_idx[ok], np.clip(start[ok], 0, N_HOURS)), 1)
    np.add.at(diff, (o_idx[ok], np.clip(end[ok], 0, N_HOURS)), -1)
    out[:, :, 7] = np.cumsum(diff, axis=1)[:, :N_HOURS]
    return out


# ----------------------------------------------------------------------------- погода
WEATHER_FEATURES = [
    "temp_f", "dewpoint_f", "rel_humidity", "wind_kt", "wind_u", "wind_v", "gust_excess_kt",
    "visibility_mi", "altimeter_inhg", "precip_in", "ceiling_kft", "cloud_cover",
    "wx_rain", "wx_snow", "wx_fog_mist", "wx_thunder", "wx_freezing", "wx_stale",
]
COVER = {"CLR": 0, "SKC": 0, "NCD": 0, "NSC": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 4}


def weather_from_metar(w: pd.DataFrame, tz: str, grid_start: pd.Timestamp, n_hours: int) -> np.ndarray:
    """METAR одной станции (колонки IEM, valid в UTC) -> почасовая сетка [n_hours, WEATHER_FEATURES]."""
    w = w.copy()
    w["valid"] = pd.to_datetime(w["valid"]).dt.tz_localize("UTC").dt.tz_convert(tz).dt.tz_localize(None)
    num = ["tmpf", "dwpf", "relh", "drct", "sknt", "gust", "vsby", "alti", "p01i",
           "skyl1", "skyl2", "skyl3"]
    for c in num:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    f = pd.DataFrame(index=w.index)
    f["temp_f"] = w["tmpf"]
    f["dewpoint_f"] = w["dwpf"]
    f["rel_humidity"] = w["relh"]
    f["wind_kt"] = w["sknt"]
    rad = np.deg2rad(w["drct"].fillna(0))
    f["wind_u"] = w["sknt"] * np.sin(rad)
    f["wind_v"] = w["sknt"] * np.cos(rad)
    f["gust_excess_kt"] = (w["gust"] - w["sknt"]).clip(lower=0).fillna(0)
    f["visibility_mi"] = w["vsby"].clip(upper=10)
    f["altimeter_inhg"] = w["alti"]
    f["precip_in"] = w["p01i"].fillna(0)
    ceil = pd.Series(np.inf, index=w.index)
    cover = pd.Series(0.0, index=w.index)
    for i in (1, 2, 3):
        c = w[f"skyc{i}"].astype(str).str.strip()
        cover = np.maximum(cover, c.map(COVER).fillna(0))
        is_ceil = c.isin(["BKN", "OVC", "VV"])
        ceil = ceil.where(~is_ceil | (w[f"skyl{i}"] >= ceil), w[f"skyl{i}"])
    f["ceiling_kft"] = ceil.clip(upper=12000).fillna(12000).replace(np.inf, 12000) / 1000
    f["cloud_cover"] = cover
    wx = w["wxcodes"].fillna("").astype(str)
    f["wx_rain"] = wx.str.contains(r"RA|DZ").astype(float)
    f["wx_snow"] = wx.str.contains(r"SN|SG|PL|GS|IC").astype(float)
    f["wx_fog_mist"] = wx.str.contains(r"FG|BR|HZ").astype(float)
    f["wx_thunder"] = wx.str.contains(r"TS").astype(float)
    f["wx_freezing"] = wx.str.contains(r"FZ").astype(float)

    f["h"] = ((w["valid"] - grid_start) // pd.Timedelta(hours=1)).to_numpy()
    f = f[(f["h"] >= 0) & (f["h"] < n_hours)]
    # в часовую ячейку попадает последнее наблюдение внутри часа (обычно :51)
    hourly = f.groupby("h").last().reindex(range(n_hours))
    stale = hourly["temp_f"].isna().astype(float)
    # Пропуск часа: берём последнее известное наблюдение (это то, что реально
    # знал бы диспетчер), а флаг wx_stale говорит модели, что данные устарели.
    hourly = hourly.ffill().bfill()
    hourly["wx_stale"] = stale
    return hourly[WEATHER_FEATURES].to_numpy(np.float32)


def build_weather() -> np.ndarray:
    A = len(AIRPORT_LIST)
    out = np.zeros((A, N_HOURS, len(WEATHER_FEATURES)), dtype=np.float32)
    for a, (st, tz) in enumerate(AIRPORTS.items()):
        w = pd.read_csv(IEM_DIR / f"{st}_{YEAR}.csv", low_memory=False)
        out[a] = weather_from_metar(w, tz, GRID_START, N_HOURS)
        stale = out[a, :, WEATHER_FEATURES.index("wx_stale")]
        print(f"  {st}: {len(w):,} METAR, пропущенных часов {int(stale.sum())} ({stale.mean():.1%})")
    return out


# ----------------------------------------------------------------------------- рейсы
STATIC_NUM = [
    "dep_hour_sin", "dep_hour_cos", "days_to_holiday",
    "distance", "crs_elapsed", "origin_sched_dep_same_hour", "dest_sched_arr_same_hour",
    "has_prev_leg", "prev_sched_turn_min", "prev_dep_known", "prev_dep_delay",
    "prev_arr_known", "prev_arr_delay", "prev_pending_min",
]
# month и day-of-year НЕ используются: при хронологическом разбиении одного года
# месяцы теста (ноя–дек) не встречаются в train -> неизвестная категория / экстраполяция.
STATIC_CAT = ["carrier", "origin", "dest", "day_of_week", "dep_hour"]


def build_flights(df: pd.DataFrame, traffic: np.ndarray) -> pd.DataFrame:
    # --- цепочки бортов (предыдущий рейс того же самолёта) — по всему набору, включая отменённые
    t = df[df["Tail_Number"].notna() & (df["Tail_Number"].str.len() > 2)]
    t = t.sort_values(["Tail_Number", "sched_dep"])
    same = t["Tail_Number"].eq(t["Tail_Number"].shift())
    prev = t.shift()
    link = pd.DataFrame({
        "prev_ok": same & prev["Dest"].eq(t["Origin"])
                   & ((t["sched_dep"] - prev["sched_dep"]) < pd.Timedelta(hours=18)),
        "prev_sched_dep": prev["sched_dep"], "prev_sched_arr": prev["sched_arr"],
        "prev_actual_dep": prev["actual_dep"], "prev_actual_arr": prev["actual_arr"],
        "prev_DepDelay": prev["DepDelay"], "prev_ArrDelay": prev["ArrDelay"],
    }, index=t.index)
    df = df.join(link)
    df["prev_ok"] = df["prev_ok"].fillna(False).astype(bool)

    # --- только вылеты из выбранных аэропортов, состоявшиеся (есть задержка вылета)
    f = df[df["Origin"].isin(AIRPORT_LIST) & (df["Cancelled"] == 0) & df["DepDelay"].notna()].copy()
    print(f"Примеров (вылеты из {len(AIRPORT_LIST)} аэропортов, без отменённых): {len(f):,}")

    cutoff = f["sched_dep"] - pd.Timedelta(hours=HORIZON_H)
    f["cutoff"] = cutoff
    # окно сетки: часы, полностью завершившиеся к cutoff -> [floor(cutoff)-S, floor(cutoff))
    f["grid_end_idx"] = hour_index(cutoff)  # исключающая граница
    f = f[f["grid_end_idx"] - SEQ_STEPS_STORED >= hour_index(pd.Series([pd.Timestamp(f"{YEAR}-01-01")]))[0]]
    cutoff = f["cutoff"]

    code = {a: i for i, a in enumerate(AIRPORT_LIST)}
    f["origin_idx"] = f["Origin"].map(code).astype(int)

    # --- календарь
    hour = f["sched_dep"].dt.hour + f["sched_dep"].dt.minute / 60
    f["dep_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["dep_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    doy = f["sched_dep"].dt.day_of_year
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365)
    hol = USFederalHolidayCalendar().holidays(f"{YEAR - 1}-12-01", f"{YEAR + 1}-01-31")
    d = f["sched_dep"].dt.normalize().to_numpy()
    dist = np.min(np.abs(d[:, None] - hol.to_numpy()[None, :]), axis=1) / np.timedelta64(1, "D")
    f["days_to_holiday"] = np.minimum(dist, 14)

    f["distance"] = f["Distance"]
    f["crs_elapsed"] = f["CRSElapsedTime"].fillna(f["Distance"] / 8 + 30)

    # --- расписание (известно заранее): загрузка в час вылета/прилёта
    h_dep = hour_index(f["sched_dep"])
    f["origin_sched_dep_same_hour"] = traffic[f["origin_idx"].to_numpy(), np.clip(h_dep, 0, N_HOURS - 1), 0]
    d_idx = f["Dest"].map(code).fillna(-1).astype(int).to_numpy()
    h_arr = np.clip(hour_index(f["sched_arr"]), 0, N_HOURS - 1)
    f["dest_sched_arr_same_hour"] = np.where(d_idx >= 0, traffic[np.maximum(d_idx, 0), h_arr, 1], -1)
    # -1 = аэропорт назначения вне 15 крупнейших (нет данных о его загрузке)

    # --- предыдущий рейс самолёта: только то, что известно к cutoff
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
    # предыдущий рейс должен был уже вылететь, но к cutoff ещё не вылетел -> задержка >= ...
    pending = p & ~dep_known & (f["prev_sched_dep"] < cutoff)
    f["prev_pending_min"] = np.where(pending, (cutoff - f["prev_sched_dep"]).dt.total_seconds() / 60, 0)

    # --- категориальные
    f["carrier"] = f["Reporting_Airline"].astype(str)
    f["origin"] = f["Origin"]
    f["dest"] = f["Dest"]
    f["day_of_week"] = f["DayOfWeek"].astype(int)          # 1 = понедельник (BTS)
    f["month"] = f["Month"].astype(int)
    f["dep_hour"] = f["sched_dep"].dt.hour.astype(int)

    # --- цели (только для обучения/оценки, не входы!)
    f["DEP_DEL15"] = (f["DepDelay"] >= DELAY_THRESHOLD).astype(np.int8)
    f["DEP_DELAY_MIN"] = f["DepDelayMinutes"].astype(np.float32)  # ранние вылеты = 0 (определение BTS)

    f["split"] = np.where(f["sched_dep"] < TRAIN_END, "train",
                          np.where(f["sched_dep"] < VAL_END, "val", "test"))

    keep = (["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Tail_Number",
             "sched_dep", "cutoff", "origin_idx", "grid_end_idx", "split", "month"]
            + STATIC_CAT + STATIC_NUM + ["DepDelay", "DEP_DEL15", "DEP_DELAY_MIN"])
    f = f[keep].reset_index(drop=True)
    for c in STATIC_NUM:
        f[c] = f[c].astype(np.float32)
    return f


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print("Загрузка BTS…")
    df = load_bts()
    print("Почасовая загруженность…")
    traffic = build_traffic(df)
    print("Погода METAR…")
    weather = build_weather()
    grid = np.concatenate([weather, traffic], axis=2)
    feat_names = WEATHER_FEATURES + TRAFFIC_FEATURES
    np.savez_compressed(PROCESSED_DIR / "grid.npz", grid=grid)
    meta = {"airports": AIRPORT_LIST, "grid_start": str(GRID_START), "n_hours": N_HOURS,
            "seq_features": feat_names, "static_num": STATIC_NUM, "static_cat": STATIC_CAT,
            "horizon_h": HORIZON_H, "seq_steps_stored": SEQ_STEPS_STORED,
            "train_end": TRAIN_END, "val_end": VAL_END}
    (PROCESSED_DIR / "grid_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Рейсы и статические признаки…")
    flights = build_flights(df, traffic)
    flights.to_parquet(PROCESSED_DIR / "flights.parquet", index=False)
    print(flights["split"].value_counts())
    print(flights.groupby("split")[["DEP_DEL15", "DEP_DELAY_MIN"]].mean())
    print("Готово:", PROCESSED_DIR)


if __name__ == "__main__":
    main()
