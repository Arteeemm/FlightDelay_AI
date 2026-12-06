"""Аудит датасета Mendeley «Dataset for Flight Departure Delay Prediction» (v2).

Читает input_data.csv по частям (2 ГБ не помещаем в память целиком) и сохраняет
сводку в results/metrics/mendeley_audit.json + печатает основные выводы.

Запуск:  python src/audit_mendeley.py [путь_к_csv]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import MENDELEY_DIR, RESULTS_DIR  # noqa: E402

LEAKY = {  # известны только после вылета/прилёта или за пределами момента прогноза
    "DEP_DELAY", "DEP_DELAY_NEW", "DEP_DEL15", "ARR_DELAY", "ARR_DELAY_NEW", "ARR_DEL15",
    "ACTUAL_ELAPSED_TIME", "AIR_TIME", "CARRIER_DELAY", "WEATHER_DELAY", "NAS_DELAY",
    "SECURITY_DELAY", "LATE_AIRCRAFT_DELAY", "DEP_1hrpost_num", "Arr_1hrpost_num",
    "Actual_Turnarnd", "Diff_in_turnarnd", "longTurnaround", "Actual_ARR_dt_Ori",
    "Actual_DEP_dt_EST", "Actual_ARR_dt_EST", "Actual_ARR_dt_Local",
    "late_airjet_when_turnaround_within_180", "affected_turnaround_lessthan120",
    "affected_turnaround_lessthan90", "affected_turnaround_lessthan60",
    "affected_turnaround_lessthan45",
    # дневные агрегаты погоды включают часы ПОСЛЕ момента прогноза
    "max_temp_f", "min_temp_f", "max_dewpoint_f", "min_dewpoint_f", "precip_in",
    "avg_wind_speed_kts", "snow_in", "avg_feel",
}


def main(path: Path):
    rows, dup = 0, 0
    na = Counter()
    dates_min, dates_max = None, None
    origins, dests, carriers = Counter(), Counter(), Counter()
    del15 = Counter()
    delay_sum, delay_n = 0.0, 0
    per_day_weather = None
    columns, dtypes, head = None, None, None
    seen = set()
    for chunk in pd.read_csv(path, chunksize=500_000, low_memory=False):
        if columns is None:
            columns = list(chunk.columns)
            dtypes = {c: str(t) for c, t in chunk.dtypes.items()}
            head = chunk.head(5).to_dict(orient="records")
            # проверка: меняется ли погода внутри одного дня/аэропорта (есть ли временной ряд)
            g = chunk.groupby(["FL_DATE", "ORIGIN"])["max_temp_f"].nunique()
            per_day_weather = float((g > 1).mean())
        rows += len(chunk)
        na.update(chunk.isna().sum().to_dict())
        d = pd.to_datetime(chunk["FL_DATE"])
        dates_min = min(dates_min, d.min()) if dates_min is not None else d.min()
        dates_max = max(dates_max, d.max()) if dates_max is not None else d.max()
        origins.update(chunk["ORIGIN"].value_counts().to_dict())
        dests.update(chunk["DEST"].value_counts().to_dict())
        carriers.update(chunk["OP_CARRIER"].value_counts().to_dict())
        del15.update(chunk["DEP_DEL15"].value_counts(dropna=False).to_dict())
        delay_sum += chunk["DEP_DELAY_NEW"].sum()
        delay_n += chunk["DEP_DELAY_NEW"].notna().sum()
        key = pd.util.hash_pandas_object(
            chunk[["FL_DATE", "OP_CARRIER", "ORIGIN", "DEST", "Scheduled_DEP"]], index=False)
        before = len(seen)
        seen.update(key.tolist())
        dup += len(chunk) - (len(seen) - before)
        print(f"  прочитано {rows:,} строк", flush=True)

    audit = {
        "file": path.name, "size_bytes": path.stat().st_size, "rows": rows,
        "n_columns": len(columns), "columns": columns, "dtypes": dtypes,
        "date_min": str(dates_min.date()), "date_max": str(dates_max.date()),
        "n_origin_airports": len(origins), "n_dest_airports": len(dests),
        "n_carriers": len(carriers), "carriers": dict(carriers.most_common()),
        "top10_origins": dict(origins.most_common(10)),
        "missing_values": {k: int(v) for k, v in na.items() if v > 0},
        "duplicate_flights": int(dup),
        "dep_del15_counts": {str(k): int(v) for k, v in del15.items()},
        "mean_dep_delay_new_min": delay_sum / max(delay_n, 1),
        "share_day_airport_with_varying_weather": per_day_weather,
        "leaky_or_post_cutoff_columns": sorted(c for c in columns if c in LEAKY),
        "has_tail_number": "TAIL_NUM" in columns or "Tail_Number" in columns,
        "head": head,
    }
    out = RESULTS_DIR / "metrics" / "mendeley_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"\nСтрок: {rows:,}, колонок: {len(columns)}, период {audit['date_min']} … {audit['date_max']}")
    print(f"Аэропортов вылета: {len(origins)}, авиакомпаний: {len(carriers)}, дубликатов: {dup:,}")
    print(f"DEP_DEL15: {audit['dep_del15_counts']}")
    print(f"Доля (день, аэропорт) с меняющейся в течение дня погодой: {per_day_weather:.3f}")
    print("=> погода в Mendeley — дневные агрегаты, НЕ временной ряд" if per_day_weather < 0.01 else "")
    print(f"Колонок с утечкой/после момента прогноза: {len(audit['leaky_or_post_cutoff_columns'])}")
    print("Сохранено:", out)


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else MENDELEY_DIR / "input_data.csv"
    main(p)
