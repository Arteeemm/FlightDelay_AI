"""FlightDelay AI — графический интерфейс (Streamlit).

Запуск из корня проекта:
    streamlit run app/app.py

Нужны: data/processed/*, models/preprocessor.json и хотя бы одна обученная модель
models/<name>/model.keras (скачать папку models с Google Drive после обучения в Colab).
"""
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predictor import FlightDelayPredictor, model_title  # noqa: E402

AIRPORTS = {
    "ATL": "Атланта", "DFW": "Даллас / Форт-Уэрт", "DEN": "Денвер", "ORD": "Чикаго О'Хара",
    "LAX": "Лос-Анджелес", "CLT": "Шарлотт", "LAS": "Лас-Вегас", "PHX": "Финикс",
    "MCO": "Орландо", "SEA": "Сиэтл", "JFK": "Нью-Йорк, Кеннеди", "EWR": "Ньюарк",
    "SFO": "Сан-Франциско", "BOS": "Бостон", "LGA": "Нью-Йорк, Ла-Гуардия",
}
CARRIERS = {
    "9E": "Endeavor Air", "AA": "American Airlines", "AS": "Alaska Airlines", "B6": "JetBlue",
    "DL": "Delta Air Lines", "F9": "Frontier", "G4": "Allegiant Air", "HA": "Hawaiian Airlines",
    "MQ": "Envoy Air", "NK": "Spirit Airlines", "OH": "PSA Airlines", "OO": "SkyWest",
    "UA": "United Airlines", "WN": "Southwest", "YX": "Republic Airways",
}
SPLIT_RU = {"train": "обучающая выборка", "val": "валидационная выборка", "test": "тестовая выборка"}

st.set_page_config(page_title="FlightDelay AI", page_icon="✈", layout="wide")
st.markdown("""
<style>
.fd-card {border:1px solid rgba(128,128,128,.35); border-radius:14px; padding:18px 22px; margin-bottom:12px;}
.fd-route {display:flex; align-items:center; gap:28px;}
.fd-code {font-size:2.6rem; font-weight:700; line-height:1;}
.fd-city {opacity:.7; font-size:.9rem;}
.fd-arrow {font-size:1.6rem; opacity:.6; text-align:center;}
.fd-big {font-size:2.4rem; font-weight:700; line-height:1.1;}
.fd-label {opacity:.7; font-size:.85rem; margin-bottom:4px;}
.fd-risk {display:inline-block; padding:2px 10px; border-radius:10px; font-weight:600; font-size:.9rem;}
.fd-low {background:rgba(46,160,67,.18); color:#2ea043;}
.fd-mid {background:rgba(210,153,34,.20); color:#c48a10;}
.fd-high {background:rgba(218,54,51,.18); color:#da3633;}
.fd-bar {height:10px; border-radius:5px; background:rgba(128,128,128,.2); overflow:hidden; margin-top:8px;}
.fd-bar > div {height:100%;}
</style>""", unsafe_allow_html=True)


# ============================================================================ данные
@st.cache_resource(show_spinner="Загружаю датасет и модели…")
def get_predictor():
    models_dir = os.environ.get("FLIGHTDELAY_MODELS_DIR")
    return FlightDelayPredictor(models_dir=models_dir) if models_dir else FlightDelayPredictor()


@st.cache_data
def load_levels(_fp):
    """Квантили загруженности (рейсов по расписанию в час вылета) по аэропортам."""
    f = _fp.flights[_fp.flights["split"] == "train"]
    return f.groupby("origin")["origin_sched_dep_same_hour"].quantile([1 / 3, 2 / 3]).unstack()


try:
    fp = get_predictor()
except FileNotFoundError as e:
    st.error(f"Не найдены файлы датасета или препроцессора: {e}")
    st.stop()

models = fp.available_models()
if not models:
    st.title("✈ FlightDelay AI")
    st.error("Не найдено ни одной обученной модели. Скачайте с Google Drive папку "
             "`FlightDelay_AI/models` (после обучения в Colab) и положите её в корень проекта, "
             "чтобы получилось `models/gru/model.keras`, `models/lstm/model.keras` и т. д.")
    st.stop()


# ============================================================================ помощники
def risk(p, thr):
    if p >= thr:
        return "Высокий риск", "fd-high", "#da3633"
    if p >= 0.6 * thr:
        return "Умеренный риск", "fd-mid", "#d29922"
    return "Низкий риск", "fd-low", "#2ea043"


def fmt_time(ts):
    return pd.Timestamp(ts).strftime("%H:%M")


def c_from_f(f):
    return (f - 32) * 5 / 9


def weather_text(w):
    """Короткое описание погоды по последнему часу окна (сырые значения METAR)."""
    parts = []
    if w["wx_thunder"] > 0:
        parts.append("гроза")
    if w["wx_snow"] > 0:
        parts.append("снег")
    if w["wx_freezing"] > 0:
        parts.append("переохлаждённые осадки")
    if w["wx_rain"] > 0 and w["wx_thunder"] == 0:
        parts.append("дождь")
    if w["wx_fog_mist"] > 0:
        parts.append("туман/дымка")
    if not parts:
        parts.append(["ясно", "малооблачно", "переменная облачность", "облачно", "пасмурно"]
                     [int(np.clip(w["cloud_cover"], 0, 4))])
    wind = w["wind_kt"] * 0.514
    s = f"{', '.join(parts).capitalize()}, {c_from_f(w['temp_f']):.0f} °C, ветер {wind:.0f} м/с"
    if w["gust_excess_kt"] > 0:
        s += f" (порывы до {(w['wind_kt'] + w['gust_excess_kt']) * 0.514:.0f})"
    if w["visibility_mi"] < 5:
        s += f", видимость {w['visibility_mi'] * 1.609:.1f} км"
    return s


def load_text(row):
    lv = load_levels(fp)
    n = row["origin_sched_dep_same_hour"]
    q1, q2 = lv.loc[row["origin"]]
    level = "Высокая" if n > q2 else ("Средняя" if n > q1 else "Низкая")
    return level, int(n)


def prev_leg_text(row):
    if row["has_prev_leg"] == 0:
        return "первый рейс борта за день — предыдущего рейса нет"
    if row["prev_dep_known"] == 1:
        d = row["prev_dep_delay"]
        s = "вылетел вовремя" if d < 15 else f"вылетел с задержкой {d:.0f} мин"
        if row["prev_arr_known"] == 1:
            a = row["prev_arr_delay"]
            s += ", уже прилетел" + ("" if a < 15 else f" (опоздание {a:.0f} мин)")
        return "предыдущий рейс борта " + s
    if row["prev_pending_min"] > 0:
        return f"⚠ предыдущий рейс борта ещё не вылетел, хотя должен был {row['prev_pending_min']:.0f} мин назад"
    return "предыдущий рейс борта по расписанию вылетает позже момента прогноза"


def flight_card(row, p, minutes, thr, show_fact):
    label, cls, color = risk(p, thr)
    exp_dep = row["sched_dep"] + pd.Timedelta(minutes=float(np.round(minutes)))
    w = fp.window_table(row, 3).iloc[-1]
    level, n_sched = load_text(row)
    carrier = CARRIERS.get(row["carrier"], row["carrier"])
    delay_txt = (f"за последний час вылетело {w['dep_cnt']:.0f}, средняя задержка {w['dep_delay_mean']:.0f} мин"
                 if w["dep_cnt"] > 0 else "за последний час вылетов не было")
    st.markdown(f"""
<div class="fd-card">
  <div class="fd-route">
    <div><div class="fd-code">{row['origin']}</div><div class="fd-city">{AIRPORTS.get(row['origin'], '')}</div></div>
    <div class="fd-arrow">✈ ──────▶<div class="fd-city">{row['carrier']} {int(row['Flight_Number_Reporting_Airline'])} · {carrier}</div></div>
    <div><div class="fd-code">{row['dest']}</div><div class="fd-city">борт {row['Tail_Number']}</div></div>
    <div style="margin-left:auto; text-align:right">
      <div class="fd-label">Вылет по расписанию</div><div class="fd-big">{fmt_time(row['sched_dep'])}</div>
      <div class="fd-city">{pd.Timestamp(row['sched_dep']).strftime('%d.%m.%Y')}, местное время</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""<div class="fd-card"><div class="fd-label">Вероятность задержки ≥ 15 мин</div>
<div class="fd-big">{p:.0%}</div><span class="fd-risk {cls}">{label}</span>
<div class="fd-bar"><div style="width:{p * 100:.0f}%; background:{color}"></div></div></div>""",
                    unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="fd-card"><div class="fd-label">Ожидаемая задержка</div>
<div class="fd-big">{minutes:.0f} мин</div><div class="fd-city">среднее с учётом вероятности</div></div>""",
                    unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="fd-card"><div class="fd-label">Ожидаемый вылет</div>
<div class="fd-big">{fmt_time(exp_dep)}</div><div class="fd-city">прогноз сделан в {fmt_time(row['cutoff'])} (за 3 ч)</div></div>""",
                    unsafe_allow_html=True)

    st.markdown(f"""<div class="fd-card">
<b>Что знала модель на {fmt_time(row['cutoff'])}</b><br>
🌦 Погода в {row['origin']}: {weather_text(w)}<br>
🛫 Загруженность аэропорта: <b>{level}</b> — {n_sched} вылетов по расписанию в час отправления,
очередь на вылет {w['dep_backlog']:.0f} рейс(ов), {delay_txt}<br>
🔁 Ротация борта: {prev_leg_text(row)}
</div>""", unsafe_allow_html=True)

    if show_fact:
        fact = row["DEP_DELAY_MIN"]
        ok = (p >= thr) == bool(row["DEP_DEL15"])
        st.info(f"**Факт** ({SPLIT_RU[row['split']]}): рейс вылетел "
                + ("вовремя или раньше" if fact == 0 else f"с задержкой **{fact:.0f} мин**")
                + f" — прогноз {'✅ верный' if ok else '❌ ошибочный'} (порог модели {thr:.0%}).")


# ============================================================================ боковая панель
with st.sidebar:
    st.title("✈ FlightDelay AI")
    st.caption("Прогноз задержки вылета за 3 часа до отправления. "
               "Нейросети: LSTM, GRU, CNN-LSTM (TensorFlow/Keras).")
    cmp = fp.comparison().set_index("model") if len(fp.comparison()) else None

    def model_label(m):
        s = model_title(m)
        if cmp is not None and m in cmp.index:
            s += f" — PR-AUC {cmp.loc[m, 'cls_pr_auc']:.3f}"
        return s

    model_name = st.selectbox("Модель", models, format_func=model_label)
    thr = fp.threshold(model_name)
    st.caption(f"Порог «задержка / нет»: {thr:.0%} (подобран по F1 на валидации)")
    show_fact = st.toggle("Показывать фактический результат", value=True)
    st.divider()
    st.caption("Данные: BTS On-Time Performance 2023 + METAR (Iowa Environmental Mesonet), "
               "15 крупнейших аэропортов США. Train: янв–авг, val: сен–окт, test: ноя–дек 2023.")

tab_flight, tab_day, tab_live, tab_models = st.tabs(
    ["Прогноз рейса", "Аэропорт за день", "Онлайн-табло", "Сравнение моделей"])

# ============================================================================ вкладка 1
def flight_tab():
    c1, c2, c3 = st.columns([1, 1.3, 1])
    date = c1.date_input("Дата вылета", value=pd.Timestamp("2023-12-22"),
                         min_value=pd.Timestamp("2023-01-02"), max_value=pd.Timestamp("2023-12-31"),
                         format="DD.MM.YYYY")
    origin = c2.selectbox("Аэропорт вылета", list(AIRPORTS), format_func=lambda a: f"{a} — {AIRPORTS[a]}")
    query = c3.text_input("Поиск рейса", placeholder="например, DL 1234 или JFK")
    day = fp.flights_on(date, origin)
    if query.strip():
        q = query.strip().upper().replace(" ", "")
        key = (day["carrier"] + day["Flight_Number_Reporting_Airline"].astype(str))
        day = day[key.str.contains(q, regex=False) | day["dest"].str.contains(q, regex=False)
                  | day["Tail_Number"].fillna("").str.contains(q, regex=False)]
    if day.empty:
        st.warning("Нет рейсов по этим условиям.")
        return

    labels = {i: f"{fmt_time(r.sched_dep)}  {r.carrier} {r.Flight_Number_Reporting_Airline} → {r.dest}"
              for i, r in day.iterrows()}
    sel = st.selectbox(f"Рейс ({len(day)} в списке)", list(labels), format_func=labels.get)
    row = day.loc[sel]
    row_df = day.loc[[sel]]

    p, m = fp.predict(model_name, row_df)
    flight_card(row, float(p[0]), float(m[0]), thr, show_fact)

    with st.expander("Прогноз всех моделей для этого рейса"):
        rows = []
        for name in models:
            pp, mm = fp.predict(name, row_df)
            rows.append({"Модель": model_title(name), "Вероятность задержки": f"{pp[0]:.1%}",
                         "Ожидаемая задержка, мин": round(float(mm[0])),
                         "Вывод": risk(pp[0], fp.threshold(name))[0]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with st.expander("Входная последовательность (часы до момента прогноза)"):
        steps = fp.steps(model_name)
        wt = fp.window_table(row, steps)
        view = pd.DataFrame({
            "Температура, °C": c_from_f(wt["temp_f"]).round(1),
            "Ветер, м/с": (wt["wind_kt"] * 0.514).round(1),
            "Видимость, км": (wt["visibility_mi"] * 1.609).round(1),
            "Осадки, мм": (wt["precip_in"] * 25.4).round(1),
            "Нижняя граница облаков, м": (wt["ceiling_kft"] * 304.8).round(0),
            "Гроза": wt["wx_thunder"].astype(int), "Снег": wt["wx_snow"].astype(int),
            "Вылетов по расп.": wt["sched_dep_cnt"].astype(int), "Вылетело": wt["dep_cnt"].astype(int),
            "Задержано ≥15": wt["dep_del15_cnt"].astype(int),
            "Ср. задержка вылета, мин": wt["dep_delay_mean"].round(0),
            "Очередь на вылет": wt["dep_backlog"].astype(int),
        })
        view.index = [f"{t:%H:%M}–{t + pd.Timedelta(hours=1):%H:%M}" for t in wt.index]
        st.dataframe(view.T, width="stretch")
        st.caption("Каждый столбец — один час, полностью завершившийся к моменту прогноза. "
                   "Будущие часы в модель не попадают (нет утечки данных).")

    # ---------------------------------------------------------------- «что если»
    st.subheader("Что если…")
    st.caption("Измените условия и посмотрите, как модель пересчитает прогноз. "
               "Погода и очередь применяются ко всем часам входного окна.")
    steps = fp.steps(model_name)
    base_w = fp.window_table(row, steps).iloc[-1]
    k = f"{sel}_{model_name}"
    # значения по умолчанию = последний час окна; признак подменяется, только если его изменили
    d_wind = int(round(base_w["wind_kt"] * 0.514))
    d_gust = int(round(base_w["gust_excess_kt"] * 0.514))
    d_vis = float(min(round(base_w["visibility_mi"] * 1.609 * 2) / 2, 16.0))
    d_precip = float(min(round(base_w["precip_in"] * 25.4 * 2) / 2, 20.0))
    d_thunder, d_snow = bool(base_w["wx_thunder"]), bool(base_w["wx_snow"])
    d_backlog = int(min(base_w["dep_backlog"], 80))
    a1, a2, a3 = st.columns(3)
    wind = a1.slider("Ветер, м/с", 0, 25, d_wind, key="w" + k)
    gust = a1.slider("Порывы сверх среднего ветра, м/с", 0, 15, d_gust, key="g" + k)
    vis = a2.slider("Видимость, км", 0.0, 16.0, d_vis, 0.5, key="v" + k)
    precip = a2.slider("Осадки за час, мм", 0.0, 20.0, d_precip, 0.5, key="p" + k)
    thunder = a3.toggle("Гроза", d_thunder, key="t" + k)
    snow = a3.toggle("Снег", d_snow, key="s" + k)
    backlog = a3.slider("Очередь на вылет, рейсов", 0, 80, d_backlog, key="b" + k)
    prev_opts = ["как в данных", "вылетел вовремя", "вылетел с задержкой…", "ещё не вылетел, опаздывает на…"]
    b1, b2 = st.columns([2, 1])
    prev_mode = b1.radio("Предыдущий рейс борта", prev_opts, horizontal=True, key="pm" + k)
    prev_min = b2.slider("минут", 0, 240, 60, 5, key="pmin" + k,
                         disabled=prev_mode in prev_opts[:2])

    raw = fp.raw_window(row_df, steps).copy()
    fi = fp.fi
    if wind != d_wind:
        old_wind = raw[0, :, fi["wind_kt"]].copy()
        new_wind = wind / 0.514
        scale = np.where(old_wind > 0, new_wind / np.maximum(old_wind, 1e-6), 0)
        raw[0, :, fi["wind_u"]] *= scale
        raw[0, :, fi["wind_v"]] = np.where(old_wind > 0, raw[0, :, fi["wind_v"]] * scale, new_wind)
        raw[0, :, fi["wind_kt"]] = new_wind
    if gust != d_gust:
        raw[0, :, fi["gust_excess_kt"]] = gust / 0.514
    if vis != d_vis:
        raw[0, :, fi["visibility_mi"]] = min(vis / 1.609, 10)
    if precip != d_precip:
        raw[0, :, fi["precip_in"]] = precip / 25.4
    if thunder != d_thunder:
        raw[0, :, fi["wx_thunder"]] = float(thunder)
    if snow != d_snow:
        raw[0, :, fi["wx_snow"]] = float(snow)
    if backlog != d_backlog:
        raw[0, :, fi["dep_backlog"]] = backlog

    mod = row_df.copy()
    if prev_mode != prev_opts[0]:
        mod["has_prev_leg"] = 1.0
        mod["prev_arr_known"] = 0.0
        mod["prev_arr_delay"] = 0.0
        if prev_mode == prev_opts[3]:
            mod["prev_dep_known"], mod["prev_dep_delay"], mod["prev_pending_min"] = 0.0, 0.0, float(prev_min)
        else:
            d = 0.0 if prev_mode == prev_opts[1] else float(prev_min)
            mod["prev_dep_known"], mod["prev_dep_delay"], mod["prev_pending_min"] = 1.0, d, 0.0

    p2, m2 = fp.predict(model_name, mod, raw_window=raw)
    p2, m2 = float(p2[0]), float(m2[0])
    r1, r2, r3 = st.columns(3)
    dp, dm = (p2 - p[0]) * 100, m2 - m[0]
    r1.metric("Вероятность задержки", f"{p2:.0%}", f"{dp:+.0f} п.п." if abs(dp) >= 0.5 else None,
              delta_color="inverse")
    r2.metric("Ожидаемая задержка", f"{m2:.0f} мин", f"{dm:+.0f} мин" if abs(dm) >= 0.5 else None,
              delta_color="inverse")
    r3.metric("Оценка", risk(p2, thr)[0])



with tab_flight:
    flight_tab()

# ============================================================================ вкладка 2
with tab_day:
    c1, c2 = st.columns(2)
    d2 = c1.date_input("Дата", value=pd.Timestamp("2023-12-22"), min_value=pd.Timestamp("2023-01-02"),
                       max_value=pd.Timestamp("2023-12-31"), format="DD.MM.YYYY", key="d2")
    o2 = c2.selectbox("Аэропорт", list(AIRPORTS), format_func=lambda a: f"{a} — {AIRPORTS[a]}", key="o2")
    df = fp.flights_on(d2, o2).copy()
    if df.empty:
        st.warning("Нет рейсов.")
    else:
        df["prob"], df["pred_min"] = fp.predict(model_name, df)
        n_risk = int((df["prob"] >= thr).sum())
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Рейсов за день", len(df))
        k2.metric("Прогноз: под угрозой задержки", f"{n_risk} ({n_risk / len(df):.0%})")
        k3.metric("Средняя вероятность", f"{df['prob'].mean():.0%}")
        if show_fact:
            k4.metric("Факт: задержано ≥ 15 мин", f"{int(df['DEP_DEL15'].sum())} ({df['DEP_DEL15'].mean():.0%})")

        by_h = df.groupby("dep_hour").agg(prob=("prob", "mean"), fact=("DEP_DEL15", "mean"),
                                          n=("prob", "size")).reset_index()
        series = [("prob", "Прогноз (средняя вероятность)")] + ([("fact", "Факт (доля задержанных)")] if show_fact else [])
        long = pd.concat([by_h.assign(val=by_h[c], Линия=t) for c, t in series])
        chart = (alt.Chart(long).mark_line(point=True)
                 .encode(x=alt.X("dep_hour:Q", title="Час вылета по расписанию", scale=alt.Scale(domain=[0, 23])),
                         y=alt.Y("val:Q", title="Доля / вероятность", axis=alt.Axis(format="%")),
                         color=alt.Color("Линия:N", legend=alt.Legend(orient="bottom", title=None, labelLimit=400),
                                         scale=alt.Scale(range=["#4c9be8", "#f28e2b"])),
                         tooltip=["dep_hour", alt.Tooltip("val:Q", format=".0%"), "n"])
                 .properties(height=320, title=f"{o2}, {pd.Timestamp(d2):%d.%m.%Y}: риск задержки по часам"))
        st.altair_chart(chart, width="stretch")

        st.markdown("**Рейсы с наибольшим риском**")
        top = df.nlargest(15, "prob")
        out = pd.DataFrame({
            "Вылет": top["sched_dep"].dt.strftime("%H:%M"),
            "Рейс": top["carrier"] + " " + top["Flight_Number_Reporting_Airline"].astype(str),
            "Куда": top["dest"], "Вероятность": (top["prob"] * 100).round(0).astype(int).astype(str) + "%",
            "Ожид. задержка, мин": top["pred_min"].round(0).astype(int),
        })
        if show_fact:
            out["Факт, мин"] = top["DEP_DELAY_MIN"].round(0).astype(int)
        st.dataframe(out, hide_index=True, width="stretch")

# ============================================================================ вкладка 3
with tab_models:
    c = fp.comparison()
    if c.empty:
        st.info("Нет results/metrics/comparison.csv — запустите ноутбук 08 в Colab.")
    else:
        names = {"model": "Модель", "seq_steps": "Окно, ч", "cls_pr_auc": "PR-AUC", "cls_roc_auc": "ROC-AUC",
                 "cls_f1": "F1", "cls_precision": "Precision", "cls_recall": "Recall",
                 "cls_accuracy": "Accuracy", "reg_mae_min": "MAE, мин", "reg_rmse_min": "RMSE, мин",
                 "reg_r2": "R²", "params": "Параметры", "train_time_s": "Обучение, с"}
        t = c[list(names)].rename(columns=names)
        st.markdown("**Метрики на тестовой выборке (ноябрь–декабрь 2023)**")
        st.dataframe(t.style.format({k: "{:.3f}" for k in ["PR-AUC", "ROC-AUC", "F1", "Precision", "Recall",
                                                           "Accuracy", "R²"]}
                                    | {"MAE, мин": "{:.1f}", "RMSE, мин": "{:.1f}", "Обучение, с": "{:.0f}",
                                       "Параметры": lambda v: "—" if pd.isna(v) else f"{v:,.0f}"}, na_rep="—")
                     .highlight_max(subset=["PR-AUC", "ROC-AUC", "F1"], color="rgba(46,160,67,.25)")
                     .highlight_min(subset=["MAE, мин"], color="rgba(46,160,67,.25)"),
                     hide_index=True, width="stretch")

        main = c[c["seq_steps"] == 3]
        cc1, cc2 = st.columns(2)
        for col, metric, title, sort in [(cc1, "cls_pr_auc", "PR-AUC (больше — лучше)", "-x"),
                                         (cc2, "reg_mae_min", "MAE, минуты (меньше — лучше)", "x")]:
            ch = (alt.Chart(main).mark_bar()
                  .encode(x=alt.X(f"{metric}:Q", title=None), y=alt.Y("model:N", title=None, sort=sort),
                          tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".3f")])
                  .properties(height=230, title=title))
            col.altair_chart(ch, width="stretch")
        st.caption("PR-AUC — главная метрика классификации при дисбалансе классов (задержек ≈ 16 %). "
                   "Наивная модель даёт PR-AUC ≈ 0.16, нейросети ≈ 0.54.")

    plots = sorted((fp.results_dir / "plots").glob("*.png"))
    if plots:
        st.markdown("**Графики обучения и кривые**")
        pick = st.selectbox("График", plots, format_func=lambda p: p.stem)
        st.image(str(pick), width="stretch")


# ============================================================================ вкладка «Онлайн-табло»
@st.cache_resource(show_spinner="Загружаю модель v2…")
def get_live_board():
    from live import LiveBoard
    return LiveBoard()


def live_tab():
    st.markdown("**Живое табло вылетов** — реальные рейсы ближайших 6 часов и прогноз задержки моделью v2 "
                "(обучена на 2022–2026, умеет прогнозировать за 1–6 ч до вылета).")
    v2_dir = ROOT / "models_v2"
    if not (v2_dir / "preprocessor.json").exists() or not list(v2_dir.glob("*/model.keras")):
        st.info("Модели v2 ещё не обучены. После обучения в Colab (ноутбук 09) скачайте папку "
                "`models_v2` с Google Drive в корень проекта.")
        return
    from live import LiveError, api_key, FIDS_MAX_AGE_MIN
    if not api_key():
        st.warning("Нет ключа AeroDataBox. Создайте в корне проекта файл `.env` со строкой "
                   "`AERODATABOX_KEY=ваш_ключ` (ключ RapidAPI) и перезапустите интерфейс.")
        return
    lb = get_live_board()
    c1, c2, c3 = st.columns([1.3, 1, 1])
    iata = c1.selectbox("Аэропорт", list(AIRPORTS), format_func=lambda a: f"{a} — {AIRPORTS[a]}", key="live_ap")
    names = lb.available_models()
    name = c2.selectbox("Модель v2", names, key="live_model")
    c3.write("")
    force = c3.button("Обновить табло", help=f"Новый запрос к AeroDataBox (2 единицы из 400 в месяц на "
                                              f"бесплатном тарифе). Без кнопки данные берутся из кэша "
                                              f"не старше {FIDS_MAX_AGE_MIN} мин.")
    try:
        with st.spinner("Запрашиваю табло и погоду…"):
            up, info = lb.board(iata, name, force=force)
    except LiveError as e:
        st.error(str(e))
        return
    except Exception as e:  # сеть, формат ответа
        st.error(f"Не удалось получить данные: {type(e).__name__}: {e}")
        return

    st.caption(f"Местное время в {iata}: {info['now_local']:%d.%m.%Y %H:%M} · табло получено в "
               f"{info['fetched_at']:%H:%M} · вылетов в ответе API {info['n_dep_raw']}, "
               f"после фильтра (внутренние рейсы авиакомпаний из обучающих данных) {info['n_dep']}")
    if up.empty:
        st.info("В ближайшие 6 часов нет вылетов, подходящих под модель.")
        return
    thr = float(lb.model_metrics(name).get("cls_threshold", 0.3))
    up = up.sort_values("sched")
    k1, k2, k3 = st.columns(3)
    k1.metric("Рейсов на табло", len(up))
    k2.metric("Под угрозой задержки", f"{int((up['prob'] >= thr).sum())}")
    k3.metric("Средняя вероятность", f"{up['prob'].mean():.0%}")
    exp_dep = up["sched"] + pd.to_timedelta(up["pred_min"].round(), unit="m")
    view = pd.DataFrame({
        "Вылет": up["sched"].dt.strftime("%H:%M"),
        "Рейс": up["number"], "Куда": up["far"] + " " + up["far_name"].fillna(""),
        "Через, мин": up["horizon_true_min"].round().astype(int),
        "Статус": up["status"], "Предыдущий рейс борта": up["prev_info"],
        "Вероятность задержки": up["prob"], "Ожид. задержка, мин": up["pred_min"].round().astype(int),
        "Ожид. вылет": exp_dep.dt.strftime("%H:%M"),
    })

    def color(v):
        r = risk(v, thr)[2]
        return f"background-color: {r}33"

    st.dataframe(view.style.format({"Вероятность задержки": "{:.0%}"}).map(color, subset=["Вероятность задержки"]),
                 hide_index=True, width="stretch", height=min(38 * len(view) + 40, 700))
    if (up["horizon_true_min"] < 60).any():
        st.caption("Для рейсов, до которых меньше часа, используется горизонт 1 ч — "
                   "модель обучалась на прогнозах за 1–6 ч, такие оценки приблизительные.")
    with st.expander("Что видит модель: погода и загруженность за последние 3 часа"):
        from live import TRAFFIC_FEATURES, WEATHER_FEATURES
        w = pd.DataFrame(info["window"], columns=WEATHER_FEATURES + TRAFFIC_FEATURES,
                         index=[f"{c:%H:%M}–{c + pd.Timedelta(hours=1):%H:%M}" for c in info["cells"]])
        st.dataframe(pd.DataFrame({
            "Температура, °C": c_from_f(w["temp_f"]).round(1), "Ветер, м/с": (w["wind_kt"] * 0.514).round(1),
            "Видимость, км": (w["visibility_mi"] * 1.609).round(1), "Гроза": w["wx_thunder"].astype(int),
            "Снег": w["wx_snow"].astype(int), "Вылетов по расп.": w["sched_dep_cnt"].astype(int),
            "Вылетело": w["dep_cnt"].astype(int), "Задержано ≥15": w["dep_del15_cnt"].astype(int),
            "Ср. задержка вылета, мин": w["dep_delay_mean"].round(0), "Очередь на вылет": w["dep_backlog"].astype(int),
        }).T, width="stretch")
    st.caption("Данные о рейсах: AeroDataBox (aerodatabox.com). Погода: aviationweather.gov (NOAA).")


with tab_live:
    live_tab()
