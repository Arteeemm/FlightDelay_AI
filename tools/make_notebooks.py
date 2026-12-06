"""Генерирует ноутбуки notebooks/01..08 (Google Colab-совместимые).

  python tools/make_notebooks.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = '''# --- Настройка окружения (Colab или локально) ---
import os, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_DIR = "/content/drive/MyDrive/Colab Notebooks/AI/БДЗ/FlightDelay_AI"   # папка проекта на Drive
    if not os.path.isdir(PROJECT_DIR):   # если проект лежит в другом месте — ищем его на диске
        import glob
        found = glob.glob("/content/drive/MyDrive/**/FlightDelay_AI/src/train.py", recursive=True)
        assert found, "Не найдена папка FlightDelay_AI на Google Drive — распакуйте архив"
        PROJECT_DIR = os.path.dirname(os.path.dirname(found[0]))
else:
    PROJECT_DIR = os.path.abspath("..")
os.chdir(PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json
pd.set_option("display.max_columns", 60); pd.set_option("display.width", 200)
plt.rcParams["figure.dpi"] = 110
print("Проект:", PROJECT_DIR)'''

GPU = '''import tensorflow as tf
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def save(name, cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "accelerator": "GPU", "colab": {"provenance": []}}
    nbf.write(nb, NB / name)
    print("written", name)


# =============================================================================== 01
save("01_dataset_audit.ipynb", [
    md("""
# 01. Аудит датасетов

**Зачем:** прежде чем строить модели, нужно понять, что реально лежит в данных: какие поля есть,
какие из них известны *до* момента прогноза (за 3 часа до вылета), есть ли в данных настоящие
временные ряды, пропуски, дубликаты.

Проверяем три источника:
1. **Mendeley Data — Dataset for Flight Departure Delay Prediction (v2)** — основной кандидат из обсуждения.
2. **BTS On-Time Performance** — первичные данные о рейсах (Bureau of Transportation Statistics).
3. **Iowa Environmental Mesonet (IEM) ASOS** — почасовые METAR-наблюдения погоды в аэропортах.
"""),
    code(SETUP),
    md("""
## 1. Mendeley Data

Файл `input_data.csv` (2,16 ГБ) читается по частям по 500 тыс. строк. Скрипт `src/audit_mendeley.py`
считает строки, период, аэропорты, пропуски, дубликаты и проверяет, **меняется ли погода внутри дня**.
"""),
    code('''from config import MENDELEY_DIR
from pathlib import Path
csv = MENDELEY_DIR / "input_data.csv"
audit_path = Path("results/metrics/mendeley_audit.json")
if not audit_path.exists():
    import audit_mendeley
    audit_mendeley.main(csv)
audit = json.loads(audit_path.read_text(encoding="utf-8"))
print(f"Строк: {audit['rows']:,} | колонок: {audit['n_columns']} | период: {audit['date_min']} … {audit['date_max']}")
print(f"Аэропортов вылета: {audit['n_origin_airports']} | авиакомпаний: {audit['n_carriers']} | дубликатов: {audit['duplicate_flights']:,}")
print("DEP_DEL15:", audit["dep_del15_counts"])
print(f"Средняя задержка (DEP_DELAY_NEW): {audit['mean_dep_delay_new_min']:.1f} мин")
print("Номер борта (Tail Number) есть:", audit["has_tail_number"])'''),
    code('''leaky = set(audit["leaky_or_post_cutoff_columns"])
cols = pd.DataFrame({"column": audit["columns"],
                     "dtype": [audit["dtypes"][c] for c in audit["columns"]],
                     "missing": [audit["missing_values"].get(c, 0) for c in audit["columns"]],
                     "известно за 3 ч до вылета?": ["НЕТ (утечка/будущее)" if c in leaky else "да" for c in audit["columns"]]})
cols'''),
    code('''print("Доля пар (день, аэропорт), где погода меняется в течение дня:",
      audit["share_day_airport_with_varying_weather"])
pd.DataFrame(audit["head"])[["FL_DATE","ORIGIN","CRS_DEP_1hrpre","max_temp_f","min_temp_f","precip_in",
                             "avg_wind_speed_kts","snow_in","DEP_1hrpre_num","DEP_1hrpost_num"]]'''),
    md("""
### Выводы по Mendeley

* Цели есть: `DEP_DEL15`, `DEP_DELAY_NEW` (= `DepDelayMinutes` в BTS).
* **Погода — дневные агрегаты** (`max_temp_f`, `min_temp_f`, `precip_in`, `avg_wind_speed_kts`, `snow_in`):
  одно значение на день и аэропорт. Это **не временной ряд**, и вдобавок дневной максимум/сумма включают часы
  *после* момента прогноза — то есть это утечка.
* Признаки загрузки `DEP_1hrpost_num`, `Arr_1hrpost_num`, фактические времена разворота
  (`Actual_Turnarnd`, `late_airjet_…`) тоже относятся к будущему.
* Нет номера борта (`Tail_Number`), поэтому корректно восстановить цепочку рейсов самолёта нельзя.

**Решение:** по требованию проекта мы *не создаём искусственные последовательности из одиночных снимков*.
Mendeley остаётся эталоном для сверки (тот же год 2023, те же определения целей), а обучающий
датасет собираем из первичных источников, из которых он и был сделан: **BTS + IEM (почасовой METAR)**.
"""),
    md("## 2. BTS On-Time Performance (2023)"),
    code('''from config import BTS_DIR, IEM_DIR, AIRPORTS
bts = pd.concat([pd.read_parquet(p) for p in sorted(BTS_DIR.glob("bts_2023_*.parquet"))], ignore_index=True)
print("Файлов:", len(list(BTS_DIR.glob("bts_2023_*.parquet"))), "| строк:", f"{len(bts):,}", "| колонок:", bts.shape[1])
print("Период:", bts.FlightDate.min(), "…", bts.FlightDate.max())
print("Авиакомпаний:", bts.Reporting_Airline.nunique(), "| аэропортов вылета:", bts.Origin.nunique())
dup = bts.duplicated(["FlightDate","Reporting_Airline","Flight_Number_Reporting_Airline","Origin","Dest","CRSDepTime"]).sum()
print("Дубликатов рейсов:", dup)
print(f"Отменено: {bts.Cancelled.mean():.2%} | перенаправлено: {bts.Diverted.mean():.2%}")
bts.head()'''),
    code('''miss = bts.isna().mean().sort_values(ascending=False)
miss[miss > 0].to_frame("доля пропусков")'''),
    code('''dep = bts[bts.Origin.isin(AIRPORTS) & (bts.Cancelled == 0)]
print("Проверка определения DEP_DEL15 (DepDelay>=15):",
      ((dep.DepDelay >= 15).astype(int) == dep.DepDel15).mean())
print("DepDelayMinutes = max(DepDelay, 0):", (dep.DepDelay.clip(lower=0) == dep.DepDelayMinutes).mean())
print("Пропуски DepDelay у неотменённых:", dep.DepDelay.isna().sum())'''),
    md("""
**Важно:** в BTS только времена по расписанию (`CRSDepTime`, `CRSArrTime`) известны заранее. Поля
`DepTime`, `DepDelay`, `ArrTime`, `ArrDelay` — фактические, и для *конкретного* прогнозируемого рейса они
используются только как цель. При этом фактические события **других** рейсов, произошедшие *до* момента
прогноза (сколько улетело, с какой задержкой, где сейчас самолёт), — законная информация. Из неё
строятся временные признаки загруженности.
"""),
    md("## 3. IEM ASOS — почасовой METAR"),
    code('''w = pd.read_csv(IEM_DIR / "JFK_2023.csv")
print("Колонки:", list(w.columns))
w["valid"] = pd.to_datetime(w["valid"])
step = w["valid"].diff().dt.total_seconds().div(60)
print("Шаг между наблюдениями, мин:\\n", step.describe().round(1))
print("Минуты наблюдений (обычно :51):", w["valid"].dt.minute.value_counts().head(3).to_dict())
w.head()'''),
    code('''rows = []
for st in AIRPORTS:
    d = pd.read_csv(IEM_DIR / f"{st}_2023.csv", low_memory=False)
    rows.append({"airport": st, "наблюдений": len(d),
                 **{f"пропуски {c}": d[c].isna().mean().round(3) for c in ["tmpf","sknt","vsby","alti","p01i"]}})
pd.DataFrame(rows)'''),
    md("""
### Выводы по IEM

* Частота — **1 наблюдение в час** (рутинные METAR в ~:51). Поэтому временной шаг модели = **1 час**,
  без интерполяции до 30 минут (это была бы фиктивная точность).
* Окно 3 часа → **3 временных шага**; в датасете дополнительно хранится 6 шагов для эксперимента
  «окно 3 ч vs 6 ч».
* Пропуски `p01i` (осадки за час) означают, что осадки не сообщались, → трактуем как 0.

## Итог аудита

| Источник | Что берём | Почему |
|---|---|---|
| BTS 2023 | рейсы, расписание, цели, фактические события до момента прогноза | первичные данные, есть номер борта |
| IEM ASOS | почасовые METAR для 15 аэропортов | реальные временные ряды погоды |
| Mendeley | только аудит/сверка | погода дневная, много полей с утечкой |
"""),
])

# =============================================================================== 02
save("02_exploratory_analysis.ipynb", [
    md("""
# 02. Разведочный анализ (EDA)

Анализ собранного датасета `data/processed/flights.parquet` (1 строка = 1 вылет из 15 крупнейших
аэропортов США за 2023 г.) и почасовой сетки погоды/загруженности `grid.npz`.
"""),
    code(SETUP),
    code('''from features import load_processed
grid, meta, fl = load_processed("data/processed")
print("Рейсов:", f"{len(fl):,}", "| сетка:", grid.shape, "(аэропорт × час × признак)")
fl.head()'''),
    md("## 1. Распределение целевых переменных"),
    code('''fig, ax = plt.subplots(1, 3, figsize=(16, 4))
fl["DEP_DEL15"].value_counts(normalize=True).rename({0: "≤14 мин", 1: "≥15 мин"}).plot.bar(ax=ax[0], color=["#4C72B0", "#DD8452"])
ax[0].set_title("Доля задержанных рейсов (DEP_DEL15)")
ax[1].hist(fl["DepDelay"].clip(-30, 180), bins=105, color="#4C72B0"); ax[1].set_title("Задержка вылета, мин (обрезано −30…180)")
ax[2].hist(np.log1p(fl["DEP_DELAY_MIN"]), bins=60, color="#55A868"); ax[2].set_title("log1p(DEP_DELAY_MIN)")
plt.tight_layout(); plt.show()
print(fl["DEP_DELAY_MIN"].describe(percentiles=[.5,.75,.9,.95,.99,.999]).round(1))
print(f"Ранних/вовремя (DepDelay ≤ 0): {(fl.DepDelay <= 0).mean():.1%}")'''),
    md("""
**Наблюдения:** классы несбалансированы (~1/5 задержанных), поэтому основные метрики — PR-AUC, F1, Recall.
Распределение минут сильно скошено (длинный хвост до сотен минут), поэтому регрессия обучается на
`log1p(min(минуты, 600))` с функцией потерь Huber, а метрики считаются в минутах.
"""),
    md("## 2. Время суток, день недели, сезонность"),
    code('''fig, ax = plt.subplots(1, 3, figsize=(17, 4))
fl.groupby("dep_hour")["DEP_DEL15"].mean().plot.bar(ax=ax[0], color="#4C72B0"); ax[0].set_title("Доля задержек по часу вылета")
dow = fl.groupby("day_of_week")["DEP_DEL15"].mean(); dow.index = ["Пн","Вт","Ср","Чт","Пт","Сб","Вс"]
dow.plot.bar(ax=ax[1], color="#DD8452"); ax[1].set_title("По дню недели")
fl.groupby("month")["DEP_DEL15"].mean().plot.bar(ax=ax[2], color="#55A868"); ax[2].set_title("По месяцу")
for a in ax: a.set_ylabel("доля DEP_DEL15")
plt.tight_layout(); plt.show()'''),
    md("Задержки накапливаются в течение дня (эффект «снежного кома» по цепочкам самолётов) и выше летом."),
    md("## 3. Аэропорты и авиакомпании"),
    code('''fig, ax = plt.subplots(1, 2, figsize=(16, 4))
a = fl.groupby("origin").agg(rate=("DEP_DEL15","mean"), n=("DEP_DEL15","size")).sort_values("rate")
a["rate"].plot.barh(ax=ax[0], color="#4C72B0"); ax[0].set_title("Доля задержек по аэропорту вылета")
c = fl.groupby("carrier").agg(rate=("DEP_DEL15","mean"), n=("DEP_DEL15","size")).query("n > 5000").sort_values("rate")
c["rate"].plot.barh(ax=ax[1], color="#DD8452"); ax[1].set_title("По авиакомпании (>5000 рейсов)")
plt.tight_layout(); plt.show()
a.T'''),
    md("""
## 4. Погода в окне перед прогнозом

Берём последний час окна, т.е. погоду, известную в момент прогноза (за 3 часа до вылета).
"""),
    code('''names = meta["seq_features"]; F = {n: i for i, n in enumerate(names)}
last = grid[fl["origin_idx"].to_numpy(), fl["grid_end_idx"].to_numpy() - 1]
wx = pd.DataFrame(last, columns=names); wx["DEP_DEL15"] = fl["DEP_DEL15"].to_numpy()
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
wx.groupby(pd.cut(wx.visibility_mi, [-.1, 1, 3, 5, 9.9, 10]))["DEP_DEL15"].mean().plot.bar(ax=ax[0]); ax[0].set_title("Видимость, мили")
wx.groupby(pd.cut(wx.ceiling_kft, [-.1, .5, 1, 3, 11.9, 12]))["DEP_DEL15"].mean().plot.bar(ax=ax[1]); ax[1].set_title("Нижняя граница облаков, тыс. футов")
wx.groupby(pd.cut(wx.wind_kt, [-.1, 5, 10, 15, 20, 60]))["DEP_DEL15"].mean().plot.bar(ax=ax[2]); ax[2].set_title("Ветер, узлы")
flags = {k: wx.loc[wx[k] == 1, "DEP_DEL15"].mean() for k in ["wx_rain","wx_snow","wx_fog_mist","wx_thunder","wx_freezing"]}
flags["нет явлений"] = wx.loc[wx[["wx_rain","wx_snow","wx_fog_mist","wx_thunder"]].sum(1) == 0, "DEP_DEL15"].mean()
pd.Series(flags).plot.bar(ax=ax[3], color="#C44E52"); ax[3].set_title("Погодные явления")
for a_ in ax: a_.set_ylabel("доля DEP_DEL15"); a_.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.show()'''),
    md("## 5. Загруженность аэропорта и предыдущий рейс самолёта"),
    code('''wx["dep_backlog"] = last[:, F["dep_backlog"]]; wx["dep_delay_mean"] = last[:, F["dep_delay_mean"]]
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
wx.groupby(pd.cut(wx.dep_backlog, [-1, 0, 2, 5, 10, 20, 500]))["DEP_DEL15"].mean().plot.bar(ax=ax[0]); ax[0].set_title("Не улетевшие рейсы (backlog) в момент прогноза")
wx.groupby(pd.cut(wx.dep_delay_mean, [-100, 0, 10, 20, 40, 2000]))["DEP_DEL15"].mean().plot.bar(ax=ax[1]); ax[1].set_title("Средняя задержка вылетов за последний час")
pk = fl[fl.prev_dep_known == 1]
pk.groupby(pd.cut(pk.prev_dep_delay, [-100, 0, 15, 30, 60, 120, 3000]))["DEP_DEL15"].mean().plot.bar(ax=ax[2]); ax[2].set_title("Задержка предыдущего рейса борта (если уже вылетел)")
for a_ in ax: a_.set_ylabel("доля DEP_DEL15"); a_.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.show()
print(f"Предыдущий рейс борта найден: {fl.has_prev_leg.mean():.1%}; к моменту прогноза уже вылетел: {fl.prev_dep_known.mean():.1%}; "
      f"опаздывает с вылетом (ещё не вылетел): {(fl.prev_pending_min > 0).mean():.1%}")'''),
    md("## 6. Корреляции числовых признаков с целями"),
    code('''num = fl[meta["static_num"]].copy()
for n in ["temp_f","wind_kt","visibility_mi","ceiling_kft","precip_in","dep_cnt","dep_del15_cnt","dep_delay_mean","arr_delay_mean","dep_backlog"]:
    num["seq_last_" + n] = last[:, F[n]]
num["DEP_DEL15"] = fl["DEP_DEL15"]; num["log_delay"] = np.log1p(fl["DEP_DELAY_MIN"])
corr = num.corr(method="spearman")[["DEP_DEL15","log_delay"]].drop(["DEP_DEL15","log_delay"]).sort_values("DEP_DEL15")
fig, ax = plt.subplots(figsize=(6, 9))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-.4, vmax=.4, aspect="auto")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.index); ax.set_xticks([0,1]); ax.set_xticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(2): ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im); ax.set_title("Корреляция Спирмена с целями"); plt.tight_layout(); plt.show()'''),
    md("## 7. Пропуски и выбросы"),
    code('''print("Пропуски в признаках рейсов:", int(fl[meta["static_num"]].isna().sum().sum()))
print("Пропуски в сетке:", int(np.isnan(grid).sum()))
stale = grid[:, :, F["wx_stale"]]
print(f"Часов без METAR (заполнено последним известным наблюдением): {stale.mean():.2%}")
print(f"Задержки > 600 мин (обрезаются для обучения регрессии): {(fl.DEP_DELAY_MIN > 600).sum()} рейсов ({(fl.DEP_DELAY_MIN > 600).mean():.3%})")
fl.groupby("split").agg(рейсов=("DEP_DEL15","size"), доля_задержек=("DEP_DEL15","mean"),
                        средняя_задержка=("DEP_DELAY_MIN","mean"), период_с=("sched_dep","min"), период_по=("sched_dep","max"))'''),
])

# =============================================================================== 03
save("03_data_preprocessing.ipynb", [
    md("""
# 03. Загрузка и предобработка данных

Ноутбук воспроизводит весь датасет «с нуля»:

1. `src/download_data.py` скачивает BTS (12 месяцев 2023, ~330 МБ ZIP) и METAR IEM для 15 аэропортов.
2. `src/build_dataset.py` чистит данные, сводит рейсы и погоду и строит признаки.

> В Colab удобнее один раз выполнить ячейки ниже и сохранить `data/processed` на Google Drive.
"""),
    code(SETUP),
    code('''# 1) Загрузка сырых данных (повторный запуск пропускает уже скачанные файлы)
import download_data
download_data.download_iem()
download_data.download_bts()'''),
    md("""
## Что делает `build_dataset.py`

| Шаг | Действие |
|---|---|
| Очистка | удаление дубликатов рейсов (дата+авиакомпания+номер+маршрут+время) |
| Время | `FlightDate + CRSDepTime` → локальная дата-время планового вылета; прилёт через полночь → +1 сутки |
| Факт. события | `actual_dep = sched_dep + DepDelay`, `actual_arr = sched_arr + ArrDelay` (для отменённых — нет) |
| Погода | METAR UTC → местное время аэропорта; в часовую ячейку — последнее наблюдение внутри часа; пропуск часа → последнее известное наблюдение + флаг `wx_stale` |
| Загруженность | для каждого (аэропорт, час): плановые вылеты/прилёты, фактические вылеты/прилёты, число задержанных, средние задержки, «хвост» неулетевших рейсов |
| Рейсы | только вылеты из 15 аэропортов, не отменённые (у отменённых нет задержки вылета) |
| Окно | `cutoff = плановый вылет − 3 ч`; окно = часы, **полностью закончившиеся** к `cutoff` |
| Борт | предыдущий рейс того же `Tail_Number`; его фактический вылет/прилёт используется, только если он был **до** `cutoff` |
| Цели | `DEP_DEL15 = DepDelay ≥ 15`; `DEP_DELAY_MIN = DepDelayMinutes` (ранний вылет = 0) |
| Разбиение | хронологическое: train янв–авг, val сен–окт, test ноя–дек |
"""),
    code('''# 2) Сборка датасета
import build_dataset
build_dataset.main()'''),
    md("## Признаки и момент, когда они становятся известны"),
    code('''from features import load_processed
grid, meta, fl = load_processed("data/processed")
when = {
 "carrier, origin, dest, dep_hour, day_of_week, dep_hour_*": "расписание (заранее)",
 "distance, crs_elapsed": "расписание (заранее)",
 "days_to_holiday": "календарь (заранее)",
 "origin_sched_dep_same_hour, dest_sched_arr_same_hour": "расписание (заранее)",
 "has_prev_leg, prev_sched_turn_min": "расписание борта (заранее)",
 "prev_dep_known/prev_dep_delay, prev_arr_known/prev_arr_delay": "факт ДО cutoff, иначе 0 + флаг",
 "prev_pending_min": "предыдущий рейс должен был улететь, но к cutoff ещё не улетел",
 "последовательность: погода METAR (18 признаков)": "часы до floor(cutoff)",
 "последовательность: загруженность (8 признаков)": "часы до floor(cutoff)",
 "DepTime, DepDelay, TaxiOut, WheelsOff, *Delay-причины": "НЕ используются (только цель)",
}
pd.DataFrame(when.items(), columns=["признаки", "когда известны"])'''),
    code('''print("Последовательные признаки:", meta["seq_features"])
print("Статические числовые:", meta["static_num"])
print("Категориальные:", meta["static_cat"])
fl.groupby("split").size()'''),
])

# =============================================================================== 04
save("04_temporal_sequences.ipynb", [
    md("""
# 04. Временные последовательности и проверка на утечку

Вход модели:
* `seq` — тензор **(batch, timesteps=3, features=26)**: почасовая погода + загруженность аэропорта вылета
  за 3 часа до момента прогноза;
* `num` — статические числовые признаки рейса (стандартизированы по train);
* `carrier, origin, dest, day_of_week, dep_hour` — индексы для Embedding (месяц не используется: месяцы теста не встречаются в train).
"""),
    code(SETUP),
    code('''from features import load_processed, Preprocessor, make_inputs, make_targets
from config import SEQ_STEPS
grid, meta, fl = load_processed("data/processed")
prep = Preprocessor(meta).fit(grid, fl)           # статистики только по train
grid_norm = prep.transform_grid(grid)
sample = fl[fl.split == "train"].sample(5, random_state=1)
X = make_inputs(prep, grid_norm, sample, SEQ_STEPS)
print({k: v.shape for k, v in X.items()})
print("Размеры словарей:", prep.vocab_sizes())'''),
    md("## Пример: последовательность для одного рейса"),
    code('''row = fl[(fl.origin == "ORD") & (fl.split == "train")].sort_values("DEP_DELAY_MIN").iloc[-2000]
start = pd.Timestamp(meta["grid_start"])
hours = [start + pd.Timedelta(hours=int(h)) for h in range(row.grid_end_idx - SEQ_STEPS, row.grid_end_idx)]
seq = pd.DataFrame(grid[row.origin_idx, row.grid_end_idx - SEQ_STEPS: row.grid_end_idx], columns=meta["seq_features"],
                   index=[f"{h:%H:%M}–{h + pd.Timedelta(hours=1):%H:%M}" for h in hours])
print(f"Рейс {row.carrier}{row.Flight_Number_Reporting_Airline} {row.origin}→{row.dest}, план {row.sched_dep}, "
      f"прогноз в {row.cutoff}; фактическая задержка {row.DepDelay:.0f} мин")
seq.T.round(2)'''),
    md("## Автоматические проверки отсутствия утечки"),
    code('''start = pd.Timestamp(meta["grid_start"])
window_end = start + pd.to_timedelta(fl["grid_end_idx"], unit="h")
assert (window_end <= fl["cutoff"]).all(), "окно заходит за момент прогноза!"
assert (fl["cutoff"] == fl["sched_dep"] - pd.Timedelta(hours=3)).all()
# признаки предыдущего рейса: если вылет «известен», он должен был случиться до cutoff
assert ((fl.prev_dep_known == 0) | (fl.prev_dep_delay.notna())).all()
# хронологическое разбиение без пересечений
s = fl.groupby("split")["sched_dep"].agg(["min", "max"])
assert s.loc["train", "max"] < s.loc["val", "min"] and s.loc["val", "max"] < s.loc["test", "min"]
# в признаки не попали фактические поля прогнозируемого рейса
forbidden = {"DepTime", "DepDelay", "DepDelayMinutes", "DepDel15", "TaxiOut", "WheelsOff", "ArrDelay"}
assert not forbidden & set(meta["static_num"] + meta["static_cat"] + meta["seq_features"])
print("Все проверки пройдены ✓"); s'''),
    md("""
## Проверка на «подглядывание»: перемешанная цель

Если в признаках есть утечка, модель «предскажет» даже случайную цель. Обучаем быстрый бустинг на
перемешанных метках: ROC-AUC должен быть ≈ 0.5.
"""),
    code('''from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
tr = fl[fl.split == "train"].sample(100_000, random_state=0); te = fl[fl.split == "val"].sample(50_000, random_state=0)
Xtr = make_inputs(prep, grid_norm, tr, SEQ_STEPS); Xte = make_inputs(prep, grid_norm, te, SEQ_STEPS)
flat = lambda X: np.hstack([X["seq"].reshape(len(X["num"]), -1), X["num"]])
y_shuf = np.random.default_rng(0).permutation(tr["DEP_DEL15"].to_numpy())
clf = HistGradientBoostingClassifier(max_iter=100).fit(flat(Xtr), y_shuf)
print("ROC-AUC на перемешанной цели:", round(roc_auc_score(te["DEP_DEL15"], clf.predict_proba(flat(Xte))[:, 1]), 3))'''),
    code('''# сохраняем препроцессор: он нужен при обучении и прогнозе
from pathlib import Path
Path("models").mkdir(exist_ok=True)
prep.save("models/preprocessor.json"); print("models/preprocessor.json сохранён")'''),
])


# =============================================================================== 05-07
def model_nb(fname, kind, title, desc):
    save(fname, [
        md(f"# {title}\n\n{desc}\n\nОбщее для всех моделей: двухветочная архитектура (временная ветвь + "
           "статические признаки с Embedding), две головы (`delay_prob` — sigmoid, `delay_minutes` — linear), "
           "loss = 1.0·BCE + 0.5·Huber, Adam, EarlyStopping по `val_loss`, одинаковые данные и разбиение."),
        code(SETUP),
        code(GPU),
        code(f'''from train import load_data, train
from models import build_model
from config import SEQ_STEPS
SAMPLE = 1.0          # доля train для ускорения (в Colab на T4 можно 1.0)
prep, data = load_data(SEQ_STEPS, SAMPLE)
Xtr = data["train"][1]
m = build_model("{kind}", SEQ_STEPS, Xtr["seq"].shape[-1], Xtr["num"].shape[-1], prep.vocab_sizes())
m.summary()'''),
        code(f'''model, metrics = train("{kind}", SEQ_STEPS, epochs=30, batch=2048, data=data, prep=prep)'''),
        code(f'''from IPython.display import Image, display
display(Image("results/plots/{kind}_training.png"))
pd.Series(metrics).to_frame("{kind}")'''),
        md("Метрики посчитаны на **тестовом периоде (ноябрь–декабрь)**; порог классификации подобран по F1 на валидации."),
    ])


model_nb("05_lstm.ipynb", "lstm", "05. Модель LSTM",
         "Временная ветвь: `LSTM(64, return_sequences) → Dropout → LSTM(32)`.")
model_nb("06_gru.ipynb", "gru", "06. Модель GRU",
         "Временная ветвь: `GRU(64, return_sequences) → Dropout → GRU(32)`: меньше параметров, чем у LSTM.")
model_nb("07_cnn_lstm.ipynb", "cnn_lstm", "07. Модель CNN-LSTM",
         "Временная ветвь: `Conv1D(64, k=2, causal) ×2 → Dropout → LSTM(32)`. MaxPooling не используется: "
         "при 3 часовых шагах он свернул бы временную ось до 1 шага и LSTM было бы нечего анализировать.")

# =============================================================================== 08
save("08_model_comparison.ipynb", [
    md("""
# 08. Сравнение моделей

* три нейросети (LSTM, GRU, CNN-LSTM) из ноутбуков 05–07;
* нерекуррентный контроль **Dense** — та же сеть, но последовательность просто «сплющена»
  (показывает, дают ли что-то рекуррентные слои);
* классические baseline: константа, логистическая регрессия + Ridge, градиентный бустинг;
* эксперимент с окном: 3 ч vs 6 ч наблюдений.
"""),
    code(SETUP),
    code(GPU),
    code('''from pathlib import Path
from train import train, load_data
import baselines
RUN_MISSING = True   # обучить то, чего ещё нет (dense, 6-часовые окна, baseline)
if RUN_MISSING:
    if not Path("results/metrics/baselines_3h.csv").exists():
        baselines.run(3)
    prep, data3 = None, None
    for kind in ["lstm", "gru", "cnn_lstm", "dense"]:
        if not Path(f"models/{kind}/metrics.json").exists():
            if data3 is None: prep, data3 = load_data(3)
            train(kind, 3, data=data3, prep=prep)
    data3 = None
    prep, data6 = None, None
    for kind in ["lstm", "gru", "cnn_lstm"]:
        if not Path(f"models/{kind}_6h/metrics.json").exists():
            if data6 is None: prep, data6 = load_data(6)
            train(kind, 6, data=data6, prep=prep)'''),
    code('''rows = [json.loads(p.read_text(encoding="utf-8")) for p in Path("models").glob("*/metrics.json") if p.parent.name != "baselines"]
rows += pd.read_csv("results/metrics/baselines_3h.csv").to_dict("records")
res = pd.DataFrame(rows)
cols = ["model","seq_steps","cls_pr_auc","cls_roc_auc","cls_f1","cls_precision","cls_recall","cls_accuracy","cls_threshold",
        "reg_mae_min","reg_rmse_min","reg_r2","reg_median_ae_min","params","model_size_mb","train_time_s","epochs_run"]
res = res[[c for c in cols if c in res]].sort_values(["seq_steps","cls_pr_auc"], ascending=[True, False])
res.to_csv("results/metrics/comparison.csv", index=False)
res.round(4)'''),
    code('''main = res[res.seq_steps == 3].set_index("model")
fig, ax = plt.subplots(1, 4, figsize=(20, 4))
for a, (c, t) in zip(ax, [("cls_pr_auc","PR-AUC ↑"),("cls_roc_auc","ROC-AUC ↑"),("cls_f1","F1 ↑"),("reg_mae_min","MAE, мин ↓")]):
    s = main[c].sort_values(); s.plot.barh(ax=a, color=["#C44E52" if i in ("lstm","gru","cnn_lstm") else "#8C8C8C" for i in s.index])
    a.set_title(t); a.set_xlim(s.min() * 0.95, s.max() * 1.02)
plt.tight_layout(); plt.savefig("results/plots/comparison_bars.png", dpi=120); plt.show()'''),
    code('''from sklearn.metrics import roc_curve, precision_recall_curve
from features import load_processed
_, _, fl = load_processed("data/processed")
y = fl.loc[fl.split == "test", "DEP_DEL15"].sort_index().to_numpy()
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for name in ["lstm", "gru", "cnn_lstm", "dense"]:
    p = np.load(f"models/{name}/test_predictions.npz")["prob"]
    fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
    ax[0].plot(fpr, tpr, label=name); ax[1].plot(rc, pr, label=name)
ax[0].plot([0,1],[0,1],"k--",lw=.8); ax[0].set_title("ROC (test)"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
ax[1].axhline(y.mean(), color="k", ls="--", lw=.8, label="случайная"); ax[1].set_title("Precision–Recall (test)"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
for a in ax: a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("results/plots/roc_pr_curves.png", dpi=120); plt.show()'''),
    md("## Окно 3 ч vs 6 ч"),
    code('''w = res[res.model.str.replace("_6h", "").isin(["lstm","gru","cnn_lstm"])].copy()
w["arch"] = w.model.str.replace("_6h", "")
w.pivot(index="arch", columns="seq_steps", values=["cls_pr_auc","cls_roc_auc","reg_mae_min"]).round(4)'''),
    md("## Качество регрессии: прогноз vs факт (лучшая сеть)"),
    code('''best = main.loc[["lstm","gru","cnn_lstm"], "cls_pr_auc"].idxmax()
pm = np.load(f"models/{best}/test_predictions.npz")["minutes"]
ym = fl.loc[fl.split == "test"].sort_index()["DEP_DELAY_MIN"].to_numpy()
bins = pd.cut(pm, [-.1, 2, 5, 10, 20, 40, 600])
t = pd.DataFrame({"прогноз": pm, "факт": ym, "bin": bins}).groupby("bin", observed=True).agg(
    рейсов=("факт","size"), средний_прогноз=("прогноз","mean"), средний_факт=("факт","mean"), медиана_факт=("факт","median"))
print("Лучшая сеть по PR-AUC:", best); t.round(1)'''),
    md("""
## Как читать результаты

* **PR-AUC** — главный показатель для несбалансированной классификации; у случайной модели он равен доле
  задержек в тесте (пунктир на графике).
* **Регрессия** обучается на задержке в часах (обрезка 600 мин) с Huber δ = 1 ч: для ошибок до часа это
  MSE, поэтому прогноз — условное *среднее* ожидаемой задержки. Первая версия с log1p+MAE давала медиану,
  а медиана задержки почти всегда 0 мин, т.е. регрессия вырождалась в константу.
* **MAE / RMSE / R²** в минутах. Константа «среднее train» — нижняя граница. Низкий R² ожидаем:
  длительность задержки за 3 часа до вылета предсказать гораздо труднее, чем сам факт задержки.
* Сравнение с **Dense** показывает, дают ли рекуррентные слои выигрыш на 3 часовых шагах;
  сравнение с **бустингом** показывает, дают ли нейросети выигрыш относительно сильного табличного метода.
"""),
])
