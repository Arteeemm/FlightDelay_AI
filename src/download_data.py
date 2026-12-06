"""Загрузка исходных данных.

1. BTS On-Time Performance (Reporting Carrier), помесячные ZIP за выбранные месяцы.
   Оставляем только рейсы, где ORIGIN или DEST входит в список аэропортов
   (прилёты нужны для признаков загруженности), и только нужные колонки.
2. IEM ASOS — почасовые METAR-наблюдения (routine, report_type=3) по аэропортам.

Запуск:  python src/download_data.py                       # 2023 год
        python src/download_data.py --start 2022-01 --end 2026-09
"""

import sys
import time
import zipfile

import pandas as pd
import requests

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from config import AIRPORTS, BTS_DIR, IEM_DIR  # noqa: E402
from config import YEAR as YEAR_DEFAULT  # noqa: E402

BTS_URL = ("https://transtats.bts.gov/PREZIP/"
           "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip")

BTS_COLS = [
    "FlightDate", "Month", "DayofMonth", "DayOfWeek",
    "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    "Origin", "Dest",
    "CRSDepTime", "DepTime", "DepDelay", "DepDelayMinutes", "DepDel15",
    "CRSArrTime", "ArrTime", "ArrDelay",
    "Cancelled", "Diverted", "CRSElapsedTime", "Distance",
]

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_FIELDS = ["tmpf", "dwpf", "relh", "drct", "sknt", "gust", "vsby", "alti",
              "p01i", "skyc1", "skyc2", "skyc3", "skyl1", "skyl2", "skyl3", "wxcodes"]


def download_resumable(url, path, attempts=30):
    """Загрузка с докачкой (HTTP Range): сервер BTS часто обрывает соединение."""
    for _ in range(attempts):
        pos = path.stat().st_size if path.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                if r.status_code == 416:  # уже скачано целиком
                    return
                r.raise_for_status()
                total = pos + int(r.headers.get("Content-Length", 0))
                mode = "ab" if r.status_code == 206 else "wb"
                with open(path, mode) as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            if path.stat().st_size >= total:
                return
        except Exception as e:
            print("  обрыв, докачиваю:", type(e).__name__, flush=True)
            time.sleep(5)
    raise RuntimeError(f"не удалось скачать {url}")


def month_range(start, end):
    """[(год, месяц), ...] от start до end включительно, формат 'YYYY-MM'."""
    return [(p.year, p.month) for p in pd.period_range(start, end, freq="M")]


def download_bts(months=None):
    BTS_DIR.mkdir(parents=True, exist_ok=True)
    airports = set(AIRPORTS)
    for YEAR, m in (months or [(YEAR_DEFAULT, m) for m in range(1, 13)]):
        out = BTS_DIR / f"bts_{YEAR}_{m:02d}.parquet"
        if out.exists():
            print("skip", out.name)
            continue
        url = BTS_URL.format(y=YEAR, m=m)
        zpath = BTS_DIR / "_zip" / f"bts_{YEAR}_{m:02d}.zip"
        zpath.parent.mkdir(exist_ok=True)
        download_resumable(url, zpath)
        with zipfile.ZipFile(zpath) as z:
            name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
            df = pd.read_csv(z.open(name), usecols=BTS_COLS, low_memory=False,
                             dtype={"Tail_Number": "string", "Reporting_Airline": "string"})
        total = len(df)
        df = df[df["Origin"].isin(airports) | df["Dest"].isin(airports)]
        df.to_parquet(out, index=False)
        zpath.unlink()  # zip больше не нужен
        print(f"BTS {YEAR}-{m:02d}: {total:,} рейсов всего, сохранено {len(df):,}", flush=True)


def download_iem(years=None):
    for y in (years or [YEAR_DEFAULT]):
        _download_iem_year(y)


def _download_iem_year(YEAR):
    IEM_DIR.mkdir(parents=True, exist_ok=True)
    for st in AIRPORTS:
        out = IEM_DIR / f"{st}_{YEAR}.csv"
        if out.exists():
            print("skip", out.name)
            continue
        params = [("station", st)] + [("data", f) for f in IEM_FIELDS] + [
            # берём с 31 декабря предыдущего года, чтобы были окна для первых рейсов
            ("year1", YEAR - 1), ("month1", 12), ("day1", 31),
            ("year2", YEAR + 1), ("month2", 1), ("day2", 2),
            ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"),
            ("missing", "empty"), ("trace", "0.0001"), ("direct", "no"),
            ("report_type", "3"),
        ]
        for attempt in range(5):
            try:
                r = requests.get(IEM_URL, params=params, timeout=600)
                r.raise_for_status()
                break
            except Exception as e:
                print("retry", st, e)
                time.sleep(15)
        else:
            raise RuntimeError(f"IEM {st} failed")
        out.write_bytes(r.content)
        print(f"IEM {st}: {r.text.count(chr(10)) - 1:,} наблюдений")
        time.sleep(2)  # бережно к серверу IEM


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=f"{YEAR_DEFAULT}-01", help="первый месяц, YYYY-MM")
    ap.add_argument("--end", default=f"{YEAR_DEFAULT}-12", help="последний месяц, YYYY-MM")
    a = ap.parse_args()
    months = month_range(a.start, a.end)
    download_iem(sorted({y for y, _ in months}))
    download_bts(months)
