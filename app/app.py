"""FlightDelay AI — графический интерфейс (Streamlit).

Запуск из корня проекта:
    streamlit run app/app.py

Страницы:
  * «Табло» — реальные вылеты ближайших 6 часов (AeroDataBox) и прогноз задержки моделями v2;
  * «Проверить рейс» — любой рейс 2023 года: прогноз модели v1 за 3 ч до вылета и что было на самом деле;
  * «О проекте» — как устроена система и насколько точны модели.
"""
import os
import re
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

AIRPORTS = {
    "ATL": "Атланта", "DFW": "Даллас", "DEN": "Денвер", "ORD": "Чикаго (О'Хара)",
    "LAX": "Лос-Анджелес", "CLT": "Шарлотт", "LAS": "Лас-Вегас", "PHX": "Финикс",
    "MCO": "Орландо", "SEA": "Сиэтл", "JFK": "Нью-Йорк (Кеннеди)", "EWR": "Ньюарк",
    "SFO": "Сан-Франциско", "BOS": "Бостон", "LGA": "Нью-Йорк (Ла-Гуардия)",
}
CARRIERS = {
    "9E": "Endeavor Air", "AA": "American Airlines", "AS": "Alaska Airlines", "B6": "JetBlue",
    "DL": "Delta Air Lines", "F9": "Frontier", "G4": "Allegiant Air", "HA": "Hawaiian Airlines",
    "MQ": "Envoy Air", "NK": "Spirit Airlines", "OH": "PSA Airlines", "OO": "SkyWest",
    "UA": "United Airlines", "WN": "Southwest", "YX": "Republic Airways",
}
MODEL_NAMES = {"ensemble": "Ансамбль (рекомендуется)", "gru": "GRU", "lstm": "LSTM",
               "cnn_lstm": "CNN-LSTM", "dense": "Dense (контрольная)"}

# Модели откалиброваны: вероятность 0,5 значит «задержится примерно каждый второй такой рейс».
# Поэтому для людей уровни риска заданы по самой вероятности, а не по порогу F1.
LEVELS = [(0.30, "Скорее вовремя", "low", "🟢"),
          (0.50, "Возможна задержка", "mid", "🟡"),
          (1.01, "Скорее задержится", "high", "🔴")]
COLORS = {"low": "#3fb950", "mid": "#f0b429", "high": "#f85149"}

st.set_page_config(page_title="FlightDelay AI", page_icon="✈", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -.01em;}
.fd-hero h1 {font-size: 2.1rem; margin: 0 0 .2rem 0;}
.fd-hero p {color: #9aa5b8; font-size: 1.05rem; margin: 0 0 1.2rem 0;}
.fd-muted {color: #9aa5b8;}
.fd-card {background: #141d30; border: 1px solid #24304a; border-radius: 14px; padding: 16px 20px;
          height: 100%;}
.fd-card .lbl {color: #9aa5b8; font-size: .85rem; margin-bottom: 6px;}
.fd-card .val {font-size: 1.6rem; font-weight: 700; line-height: 1.15;}
.fd-card .sub {color: #9aa5b8; font-size: .85rem; margin-top: 4px;}
.fd-pill {display: inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 600; font-size: .9rem;}
.fd-low {background: rgba(63,185,80,.15); color: #3fb950;}
.fd-mid {background: rgba(240,180,41,.15); color: #f0b429;}
.fd-high {background: rgba(248,81,73,.15); color: #f85149;}
.fd-flight {display: flex; align-items: center; gap: 28px; flex-wrap: wrap;}
.fd-code {font-size: 2.4rem; font-weight: 800; line-height: 1;}
.fd-city {color: #9aa5b8; font-size: .9rem;}
.fd-arrow {color: #f5b942; font-size: 1.4rem;}
.fd-prob {font-size: 3rem; font-weight: 800; line-height: 1;}
.fd-bar {height: 8px; border-radius: 4px; background: #24304a; overflow: hidden; margin-top: 10px;}
.fd-bar > div {height: 100%; border-radius: 4px;}
.fd-reason {display: flex; gap: 12px; padding: 9px 0; border-bottom: 1px solid #1d2840;}
.fd-reason:last-child {border-bottom: none;}
.fd-reason .ic {font-size: 1.2rem; width: 26px; text-align: center;}
.fd-reason .t {color: #9aa5b8; font-size: .8rem;}
.fd-step {background: #141d30; border: 1px solid #24304a; border-radius: 14px; padding: 16px; height: 100%;}
.fd-step .n {color: #f5b942; font-weight: 800; font-size: 1.4rem;}
.fd-step .h {font-weight: 700; margin: 4px 0;}
.fd-step .d {color: #9aa5b8; font-size: .9rem;}
.fd-legend span {margin-right: 18px; color: #9aa5b8; font-size: .9rem;}
</style>""", unsafe_allow_html=True)


# ============================================================================ общие помощники
def level(p):
    for edge, label, cls, dot in LEVELS:
        if p < edge:
            return label, cls, dot
    return LEVELS[-1][1:]


def pill(p):
    label, cls, _ = level(p)
    return f'<span class="fd-pill fd-{cls}">{label}</span>'


def card(label, value, sub=""):
    return (f'<div class="fd-card"><div class="lbl">{label}</div><div class="val">{value}</div>'
            + (f'<div class="sub">{sub}</div>' if sub else "") + "</div>")


def hero(title, text):
    st.markdown(f'<div class="fd-hero"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def reasons_html(items):
    return "".join(f'<div class="fd-reason"><div class="ic">{ic}</div><div><div class="t">{t}</div>{txt}</div></div>'
                   for ic, t, txt in items)


def c_from_f(f):
    return (f - 32) * 5 / 9


def weather_icon(w):
    if w["wx_thunder"] > 0:
        return "⛈"
    if w["wx_snow"] > 0:
        return "🌨"
    if w["wx_rain"] > 0:
        return "🌧"
    if w["wx_fog_mist"] > 0 or w["visibility_mi"] < 3:
        return "🌫"
    return ["☀", "🌤", "⛅", "🌥", "☁"][int(np.clip(w["cloud_cover"], 0, 4))]


def weather_text(w):
    """Погода по одному часу (сырые значения METAR) — коротко и по-русски."""
    parts = []
    if w["wx_thunder"] > 0:
        parts.append("гроза")
    if w["wx_snow"] > 0:
        parts.append("снег")
    if w["wx_freezing"] > 0:
        parts.append("ледяной дождь")
    if w["wx_rain"] > 0 and w["wx_thunder"] == 0:
        parts.append("дождь")
    if w["wx_fog_mist"] > 0:
        parts.append("туман")
    if not parts:
        parts.append(["ясно", "малооблачно", "переменная облачность", "облачно", "пасмурно"]
                     [int(np.clip(w["cloud_cover"], 0, 4))])
    s = f"{', '.join(parts).capitalize()}, {c_from_f(w['temp_f']):.0f} °C, ветер {w['wind_kt'] * 0.514:.0f} м/с"
    if w["gust_excess_kt"] > 0:
        s += f" (порывы до {(w['wind_kt'] + w['gust_excess_kt']) * 0.514:.0f})"
    if w["visibility_mi"] < 5:
        s += f", видимость {w['visibility_mi'] * 1.609:.1f} км"
    return s


def bad_weather(w):
    return bool(w["wx_thunder"] > 0 or w["wx_snow"] > 0 or w["wx_freezing"] > 0
                or w["visibility_mi"] < 3 or w["ceiling_kft"] < 1 or w["gust_excess_kt"] * 0.514 > 7)


def airport_text(w):
    if w["dep_cnt"] <= 0:
        return "за последний час вылетов не было"
    s = (f"за последний час задержано {w['dep_del15_cnt']:.0f} из {w['dep_cnt']:.0f} вылетов, "
         f"средняя задержка {max(w['dep_delay_mean'], 0):.0f} мин")
    if w["dep_backlog"] > 0:
        s += f"; в очереди на вылет {w['dep_backlog']:.0f} рейсов"
    return s


# ============================================================================ страница «Табло»
@st.cache_resource(show_spinner="Загружаю нейросети…")
def get_live_board():
    from live import LiveBoard
    return LiveBoard()


def plane_short(r):
    m = re.search(r"из (\w+)", str(r["prev_info"]))
    frm = m.group(1) if m else ""
    if r["tail_known"] == 0:
        return "ещё не назначен"
    if r["has_prev_leg"] == 0:
        return "первый рейс в окне табло"
    if r["prev_arr_known"] == 1:
        return f"уже прилетел из {frm}"
    if r["prev_dep_known"] == 1:
        return f"в пути из {frm}"
    if r["prev_pending_min"] > 0:
        return f"задерживается в {frm} ({r['prev_pending_min']:.0f} мин)"
    return f"ещё не вылетел из {frm}"


def plane_long(r):
    m = re.search(r"^(\S+ \S+) из (\w+)", str(r["prev_info"]))
    prev, frm = (m.group(1), m.group(2)) if m else ("", "")
    if r["tail_known"] == 0:
        return "Конкретный самолёт ещё не назначен — модель прогнозирует без данных о нём."
    if r["has_prev_leg"] == 0:
        return "Самолёт не летал в ближайшие часы — это его первый рейс в окне табло."
    if r["prev_arr_known"] == 1:
        late = r["prev_arr_delay"]
        return (f"Самолёт уже прилетел рейсом {prev} из {frm}"
                + ("" if late < 15 else f" с опозданием {late:.0f} мин") + ".")
    if r["prev_dep_known"] == 1:
        late = r["prev_dep_delay"]
        return (f"Самолёт ещё в воздухе: летит рейсом {prev} из {frm}"
                + (f", вылетел с опозданием {late:.0f} мин" if late >= 15 else "") + ".")
    if r["prev_pending_min"] > 0:
        return (f"Самолёт задерживается в {frm}: рейс {prev} должен был вылететь "
                f"{r['prev_pending_min']:.0f} мин назад, но ещё не вылетел.")
    return f"Самолёт прилетит рейсом {prev} из {frm}, который по расписанию ещё не вылетел."


def live_details(r, w, iata):
    label, cls, _ = level(r["prob"])
    color = COLORS[cls]
    exp_dep = r["sched"] + pd.Timedelta(minutes=float(round(r["pred_min"])))
    carrier = CARRIERS.get(r["carrier"], r["carrier"])
    mins = max(int(round(r["horizon_true_min"])), 0)
    left, right = st.columns([1.6, 1])
    with left:
        st.markdown(f"""<div class="fd-card"><div class="fd-flight">
<div><div class="fd-code">{iata}</div><div class="fd-city">{AIRPORTS[iata]}</div></div>
<div class="fd-arrow">✈ ───▶</div>
<div><div class="fd-code">{r['far']}</div><div class="fd-city">{r['far_name'] or ''}</div></div>
<div style="margin-left:auto;text-align:right"><div class="fd-city">Рейс {r['number']} · {carrier}</div>
<div class="fd-code">{r['sched']:%H:%M}</div><div class="fd-city">через {mins} мин</div></div>
</div></div>""", unsafe_allow_html=True)
        items = [("✈", "Самолёт", plane_long(r))]
        if w is not None:
            items += [(weather_icon(w), "Погода в аэропорту", weather_text(w)),
                      ("🛫", "Обстановка в аэропорту", airport_text(w).capitalize())]
        if r["carrier_dep_cnt_3h"] > 0:
            items.append(("🏷", f"{carrier} за последние 3 часа",
                          f"задержано {r['carrier_del15_share_3h']:.0%} из {r['carrier_dep_cnt_3h']:.0f} вылетов"))
        st.markdown(f'<div class="fd-card"><b>Что учла модель</b>{reasons_html(items)}</div>',
                    unsafe_allow_html=True)
    with right:
        st.markdown(f"""<div class="fd-card"><div class="lbl">Вероятность задержки на 15 мин и больше</div>
<div class="fd-prob" style="color:{color}">{r['prob']:.0%}</div>
<div class="fd-bar"><div style="width:{r['prob'] * 100:.0f}%;background:{color}"></div></div>
<div style="margin-top:12px">{pill(r['prob'])}</div>
<div class="lbl" style="margin-top:18px">Ожидаемое время вылета</div>
<div class="val" style="font-size:1.8rem;font-weight:700">≈ {exp_dep:%H:%M}</div>
<div class="sub">по расписанию {r['sched']:%H:%M}, ожидаемая задержка ~{max(r['pred_min'], 0):.0f} мин</div>
</div>""", unsafe_allow_html=True)


@st.dialog("Подробности рейса", width="large")
def details_dialog(r, w, iata):
    live_details(r, w, iata)


def page_board():
    hero("Табло вылетов с прогнозом задержек",
         "Реальные рейсы на ближайшие 6 часов. Для каждого нейросеть оценивает, вылетит ли он вовремя.")
    v2 = ROOT / "models_v2"
    if not (v2 / "preprocessor.json").exists() or not list(v2.glob("*/model.keras")):
        st.info("Модели v2 не найдены. Скачайте папку `models_v2` в корень проекта (см. README).")
        return
    from live import FIDS_MAX_AGE_MIN, LiveError, api_key, cached_airports

    lb = get_live_board()
    cached = cached_airports()
    has_key = bool(api_key())
    if not has_key and not cached:
        st.warning("Нет ключа AeroDataBox. Создайте в корне проекта файл `.env` со строкой "
                   "`AERODATABOX_KEY=ваш_ключ` (см. `.env.example`) и перезапустите приложение.")
        return

    c1, c2, c3 = st.columns([2.2, 1, 1], vertical_alignment="bottom")
    iata = c1.selectbox("Аэропорт вылета", list(AIRPORTS), key="live_ap",
                        format_func=lambda a: f"{AIRPORTS[a]} ({a})")
    force = c2.button("↻ Обновить", width="stretch",
                      help=f"Новый запрос табло. Без него данные берутся из кэша не старше {FIDS_MAX_AGE_MIN} мин. "
                           f"Бесплатный тариф AeroDataBox — около 200 обновлений в месяц.")
    with c3:
        with st.popover("⚙ Настройки", width="stretch"):
            name = st.selectbox("Модель", lb.available_models(), key="live_model",
                                format_func=lambda n: MODEL_NAMES.get(n, n))
            offline = st.toggle("Без интернета (последнее сохранённое табло)", value=not has_key,
                                disabled=not has_key, key="live_offline",
                                help="Для демонстрации без сети: показывает последнее табло, "
                                     "сохранённое на диске, как будто сейчас момент его получения.")

    note = None
    try:
        with st.spinner("Получаю табло и погоду…"):
            up, info = lb.board(iata, name, force=force and not offline, offline=offline)
    except Exception as e:  # нет сети, лимит API и т. п. — пробуем сохранённое табло
        if iata in cached and not offline:
            up, info = lb.board(iata, name, offline=True)
            note = f"Не удалось получить свежие данные ({e}). Показано последнее сохранённое табло."
        else:
            st.error(str(e) if isinstance(e, LiveError) else f"Не удалось получить данные: {e}")
            return

    if note:
        st.warning(note)
    when = f"{info['fetched_at']:%d.%m.%Y %H:%M}"
    st.markdown(f'<div class="fd-muted">{AIRPORTS[iata]} · местное время {info["now_local"]:%H:%M} · '
                + (f"сохранённое табло от {when}" if info["offline"] else f"данные от {info['fetched_at']:%H:%M}")
                + "</div>", unsafe_allow_html=True)
    if up.empty:
        st.info("В ближайшие 6 часов нет подходящих вылетов.")
        return

    from live import TRAFFIC_FEATURES, WEATHER_FEATURES
    w = None
    if info["window"] is not None:
        w = pd.Series(info["window"][-1], index=WEATHER_FEATURES + TRAFFIC_FEATURES)
    up = up.sort_values("sched").reset_index(drop=True)
    lv = up["prob"].map(lambda p: level(p)[1])
    n_high, n_mid = int((lv == "high").sum()), int((lv == "mid").sum())

    st.write("")
    k = st.columns(4)
    if w is not None:
        k[0].markdown(card("Погода сейчас", f"{weather_icon(w)} {c_from_f(w['temp_f']):.0f} °C",
                           weather_text(w).split(",")[0] + (" · влияет на вылеты" if bad_weather(w) else "")),
                      unsafe_allow_html=True)
        share = w["dep_del15_cnt"] / w["dep_cnt"] if w["dep_cnt"] > 0 else 0
        k[1].markdown(card("Задержки за последний час", f"{share:.0%}",
                           f"{w['dep_del15_cnt']:.0f} из {w['dep_cnt']:.0f} вылетов, в среднем "
                           f"{max(w['dep_delay_mean'], 0):.0f} мин"), unsafe_allow_html=True)
    k[2].markdown(card("Рейсов на табло", f"{len(up)}", "вылеты в ближайшие 6 часов"), unsafe_allow_html=True)
    k[3].markdown(card("Скорее задержатся", f'<span style="color:{COLORS["high"]}">{n_high}</span>',
                       f"ещё {n_mid} — возможна задержка"), unsafe_allow_html=True)

    st.write("")
    f1, f2 = st.columns([1.2, 2], vertical_alignment="bottom")
    show = f1.segmented_control("Показать", ["Все рейсы", "Только с риском"], default="Все рейсы",
                                key="live_filter", label_visibility="collapsed")
    query = f2.text_input("Поиск", placeholder="🔍  Рейс или город, например DL 1234 или Denver",
                          label_visibility="collapsed", key="live_q")
    view = up.copy()
    if show == "Только с риском":
        view = view[view["prob"] >= LEVELS[0][0]]
    if query.strip():
        q = query.strip().lower()
        view = view[view["number"].str.lower().str.replace(" ", "").str.contains(q.replace(" ", ""), regex=False)
                    | view["far"].str.lower().str.contains(q, regex=False)
                    | view["far_name"].fillna("").str.lower().str.contains(q, regex=False)]
    if view.empty:
        st.info("Ничего не найдено.")
        return

    exp_dep = view["sched"] + pd.to_timedelta(view["pred_min"].clip(lower=0).round(), unit="m")
    table = pd.DataFrame({
        "Вылет": view["sched"].dt.strftime("%H:%M"),
        "Рейс": view["number"],
        "Куда": view["far_name"].fillna(view["far"]) + " (" + view["far"] + ")",
        "Самолёт": view.apply(plane_short, axis=1),
        "Прогноз": view["prob"].map(lambda p: f"{level(p)[2]} {level(p)[0]}"),
        "Вероятность": (view["prob"] * 100).round(0),
        "Ожидаемый вылет": exp_dep.dt.strftime("%H:%M"),
    })
    st.markdown('<div class="fd-legend"><span>🟢 до 30 % — скорее вовремя</span><span>🟡 30–50 % — возможна '
                'задержка</span><span>🔴 от 50 % — скорее задержится</span><span>· нажмите на рейс, '
                'чтобы увидеть подробности</span></div>', unsafe_allow_html=True)
    event = st.dataframe(
        table, hide_index=True, width="stretch", height=min(36 * len(table) + 40, 560),
        on_select="rerun", selection_mode="single-row", key=f"live_table_{iata}",
        column_config={
            "Вылет": st.column_config.TextColumn(width="small"),
            "Рейс": st.column_config.TextColumn(width="small"),
            "Куда": st.column_config.TextColumn(width="medium"),
            "Самолёт": st.column_config.TextColumn(width="medium"),
            "Прогноз": st.column_config.TextColumn(width="medium"),
            "Вероятность": st.column_config.ProgressColumn("Вероятность задержки", min_value=0, max_value=100,
                                                           format="%.0f %%", width="medium"),
            "Ожидаемый вылет": st.column_config.TextColumn(width="small"),
        })
    rows = event.selection.rows if event and event.selection else []
    sel_key = f"live_sel_{iata}"
    if rows:
        r = view.iloc[rows[0]]
        if st.session_state.get(sel_key) != r["number"]:  # окно открывается при выборе нового рейса
            st.session_state[sel_key] = r["number"]
            details_dialog(r, w, iata)
    else:
        st.session_state.pop(sel_key, None)
    st.caption("Данные о рейсах — AeroDataBox, погода — aviationweather.gov (NOAA). "
               "Прогноз для рейсов, до которых меньше часа, приблизительный: модель обучена на горизонте 1–6 ч.")


# ============================================================================ страница «Проверить рейс»
@st.cache_resource(show_spinner="Загружаю данные 2023 года и модели…")
def get_predictor():
    from predictor import FlightDelayPredictor
    models_dir = os.environ.get("FLIGHTDELAY_MODELS_DIR")
    return FlightDelayPredictor(models_dir=models_dir) if models_dir else FlightDelayPredictor()


WEATHER_PRESETS = {
    "Ясно": dict(wx_thunder=0, wx_snow=0, wx_rain=0, wx_fog_mist=0, wx_freezing=0, visibility_mi=10,
                 precip_in=0, ceiling_kft=12, cloud_cover=0, gust_excess_kt=0),
    "Дождь": dict(wx_thunder=0, wx_snow=0, wx_rain=1, wx_fog_mist=0, visibility_mi=4, precip_in=0.15,
                  ceiling_kft=2, cloud_cover=4),
    "Гроза": dict(wx_thunder=1, wx_snow=0, wx_rain=1, visibility_mi=2, precip_in=0.4, ceiling_kft=3,
                  cloud_cover=4, gust_excess_kt=15, wind_kt=15),
    "Снегопад": dict(wx_thunder=0, wx_snow=1, wx_rain=0, temp_f=28, dewpoint_f=26, visibility_mi=1,
                     precip_in=0.05, ceiling_kft=1.5, cloud_cover=4),
    "Туман": dict(wx_thunder=0, wx_snow=0, wx_rain=0, wx_fog_mist=1, visibility_mi=0.25, precip_in=0,
                  ceiling_kft=0.2, cloud_cover=4),
}
PLANE_OPTIONS = ["Как было", "Вылетел вовремя", "Вылетел с опозданием на 1 ч", "Ещё не вылетел, опаздывает на 1 ч"]


def prev_leg_text(row):
    if row["has_prev_leg"] == 0:
        return "Это первый рейс самолёта за день."
    if row["prev_dep_known"] == 1:
        d = row["prev_dep_delay"]
        s = "Предыдущий рейс самолёта вылетел " + ("вовремя" if d < 15 else f"с опозданием {d:.0f} мин")
        if row["prev_arr_known"] == 1:
            a = row["prev_arr_delay"]
            s += " и уже прилетел" + ("" if a < 15 else f" (опоздание {a:.0f} мин)")
        return s + "."
    if row["prev_pending_min"] > 0:
        return (f"Предыдущий рейс самолёта ещё не вылетел, хотя должен был "
                f"{row['prev_pending_min']:.0f} мин назад.")
    return "Предыдущий рейс самолёта по расписанию вылетает позже — о нём пока ничего не известно."


def page_check():
    hero("Проверить рейс",
         "Выберите любой рейс 2023 года. Модель сделает прогноз так, как будто до вылета осталось 3 часа, "
         "а вы сравните его с тем, что произошло на самом деле.")
    try:
        fp = get_predictor()
    except FileNotFoundError as e:
        st.error(f"Не найдены данные 2023 года (data/processed) или модели (models): {e}")
        return
    models = fp.available_models()
    if not models:
        st.error("Не найдено обученных моделей v1 в папке `models`.")
        return
    main_models = [m for m in models if not m.endswith("_6h")] or models

    c1, c2, c3, c4 = st.columns([1.4, 1, 2.2, .8], vertical_alignment="bottom")
    origin = c1.selectbox("Аэропорт вылета", list(AIRPORTS), format_func=lambda a: f"{AIRPORTS[a]} ({a})")
    date = c2.date_input("Дата", value=pd.Timestamp("2023-12-22"), min_value=pd.Timestamp("2023-01-02"),
                         max_value=pd.Timestamp("2023-12-31"), format="DD.MM.YYYY")
    day = fp.flights_on(date, origin)
    if day.empty:
        st.warning("В этот день нет рейсов из этого аэропорта.")
        return
    labels = {i: f"{r.sched_dep:%H:%M} · {r.carrier} {r.Flight_Number_Reporting_Airline} → {r.dest}"
              for i, r in day.iterrows()}
    keys = list(labels)
    afternoon = [i for i, k in enumerate(keys) if day.loc[k, "sched_dep"].hour >= 16]
    sel = c3.selectbox(f"Рейс (всего {len(day)})", keys, format_func=labels.get,
                       index=afternoon[0] if afternoon else 0)
    with c4:
        with st.popover("⚙", width="stretch"):
            model_name = st.selectbox("Модель", main_models, key="v1_model",
                                      format_func=lambda n: MODEL_NAMES.get(n, n))
    row, row_df = day.loc[sel], day.loc[[sel]]
    p, m = (float(v[0]) for v in fp.predict(model_name, row_df))
    w = fp.window_table(row, 3).iloc[-1]
    label, cls, _ = level(p)
    color = COLORS[cls]
    exp_dep = row["sched_dep"] + pd.Timedelta(minutes=float(round(max(m, 0))))
    carrier = CARRIERS.get(row["carrier"], row["carrier"])

    st.write("")
    left, right = st.columns([1.6, 1])
    with left:
        st.markdown(f"""<div class="fd-card"><div class="fd-flight">
<div><div class="fd-code">{row['origin']}</div><div class="fd-city">{AIRPORTS.get(row['origin'], '')}</div></div>
<div class="fd-arrow">✈ ───▶</div>
<div><div class="fd-code">{row['dest']}</div><div class="fd-city">самолёт {row['Tail_Number']}</div></div>
<div style="margin-left:auto;text-align:right"><div class="fd-city">Рейс {row['carrier']}
{int(row['Flight_Number_Reporting_Airline'])} · {carrier}</div>
<div class="fd-code">{row['sched_dep']:%H:%M}</div><div class="fd-city">{row['sched_dep']:%d.%m.%Y}</div></div>
</div></div>""", unsafe_allow_html=True)
        items = [(weather_icon(w), "Погода в аэропорту", weather_text(w)),
                 ("🛫", "Обстановка в аэропорту", airport_text(w).capitalize()),
                 ("✈", "Самолёт", prev_leg_text(row))]
        st.markdown(f'<div class="fd-card"><b>Что знала модель в {row["cutoff"]:%H:%M} — за 3 часа до вылета</b>'
                    f'{reasons_html(items)}</div>', unsafe_allow_html=True)
    with right:
        fact = row["DEP_DELAY_MIN"]
        delayed = bool(row["DEP_DEL15"])
        right_guess = (p >= 0.5) == delayed if p >= 0.5 or p < LEVELS[0][0] else None
        verdict = ("✅ Прогноз совпал с фактом" if right_guess else
                   "❌ Прогноз не совпал с фактом" if right_guess is False else
                   "Прогноз осторожный: шансы примерно равны")
        seen = "день из тестовой выборки — модель его не видела" if row["split"] == "test" else \
            "день из обучающих данных"
        st.markdown(f"""<div class="fd-card"><div class="lbl">Вероятность задержки на 15 мин и больше</div>
<div class="fd-prob" style="color:{color}">{p:.0%}</div>
<div class="fd-bar"><div style="width:{p * 100:.0f}%;background:{color}"></div></div>
<div style="margin-top:12px">{pill(p)}</div>
<div class="lbl" style="margin-top:18px">Ожидаемое время вылета</div>
<div class="val" style="font-size:1.8rem;font-weight:700">≈ {exp_dep:%H:%M}</div>
<div class="lbl" style="margin-top:18px">На самом деле</div>
<div class="val" style="font-size:1.3rem;font-weight:700">{'вылетел вовремя' if fact < 15 else f'задержка {fact:.0f} мин'}</div>
<div class="sub">{verdict}<br>{seen}</div>
</div>""", unsafe_allow_html=True)

    st.write("")
    with st.expander("🔮 Что если изменить условия?", expanded=False):
        st.caption("Поменяйте погоду или ситуацию с самолётом — модель сразу пересчитает прогноз.")
        a1, a2 = st.columns(2)
        preset = a1.segmented_control("Погода", ["Как было"] + list(WEATHER_PRESETS), default="Как было",
                                      key=f"wp_{sel}")
        plane = a2.selectbox("Самолёт на предыдущем рейсе", PLANE_OPTIONS, key=f"pl_{sel}")
        steps = fp.steps(model_name)
        base_backlog = int(min(fp.window_table(row, steps).iloc[-1]["dep_backlog"], 80))
        backlog = st.slider("Очередь на вылет в аэропорту, рейсов", 0, 80, base_backlog, key=f"bl_{sel}")

        raw = fp.raw_window(row_df, steps).copy()
        fi = fp.fi
        if preset and preset != "Как было":
            for feat, val in WEATHER_PRESETS[preset].items():
                raw[0, :, fi[feat]] = val
            if "wind_kt" in WEATHER_PRESETS[preset]:
                raw[0, :, fi["wind_u"]], raw[0, :, fi["wind_v"]] = 0, -WEATHER_PRESETS[preset]["wind_kt"]
        if backlog != base_backlog:
            raw[0, :, fi["dep_backlog"]] = backlog
        mod = row_df.copy()
        if plane != PLANE_OPTIONS[0]:
            mod["has_prev_leg"], mod["prev_arr_known"], mod["prev_arr_delay"] = 1.0, 0.0, 0.0
            if plane == PLANE_OPTIONS[3]:
                mod["prev_dep_known"], mod["prev_dep_delay"], mod["prev_pending_min"] = 0.0, 0.0, 60.0
            else:
                mod["prev_dep_known"], mod["prev_pending_min"] = 1.0, 0.0
                mod["prev_dep_delay"] = 0.0 if plane == PLANE_OPTIONS[1] else 60.0
        p2, m2 = (float(v[0]) for v in fp.predict(model_name, mod, raw_window=raw))
        r1, r2, r3 = st.columns(3)
        dp = (p2 - p) * 100
        r1.metric("Вероятность задержки", f"{p2:.0%}", f"{dp:+.0f} п.п." if abs(dp) >= 0.5 else None,
                  delta_color="inverse")
        r2.metric("Ожидаемая задержка", f"{max(m2, 0):.0f} мин",
                  f"{m2 - m:+.0f} мин" if abs(m2 - m) >= 0.5 else None, delta_color="inverse")
        r3.metric("Оценка", level(p2)[0])

    with st.expander("🔬 Для специалистов: все модели и входные данные"):
        rows = []
        for name in main_models:
            pp, mm = fp.predict(name, row_df)
            rows.append({"Модель": MODEL_NAMES.get(name, name), "Вероятность задержки": f"{pp[0]:.1%}",
                         "Ожидаемая задержка, мин": round(float(max(mm[0], 0)))})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        wt = fp.window_table(row, fp.steps(model_name))
        seq = pd.DataFrame({
            "Температура, °C": c_from_f(wt["temp_f"]).round(1), "Ветер, м/с": (wt["wind_kt"] * 0.514).round(1),
            "Видимость, км": (wt["visibility_mi"] * 1.609).round(1), "Осадки, мм": (wt["precip_in"] * 25.4).round(1),
            "Гроза": wt["wx_thunder"].astype(int), "Снег": wt["wx_snow"].astype(int),
            "Вылетов по расписанию": wt["sched_dep_cnt"].astype(int), "Вылетело": wt["dep_cnt"].astype(int),
            "Задержано ≥15 мин": wt["dep_del15_cnt"].astype(int),
            "Средняя задержка, мин": wt["dep_delay_mean"].round(0), "Очередь на вылет": wt["dep_backlog"].astype(int),
        })
        seq.index = [f"{t:%H:%M}–{t + pd.Timedelta(hours=1):%H:%M}" for t in wt.index]
        st.markdown("**Последовательность, которую получает нейросеть** (каждый столбец — завершившийся час)")
        st.dataframe(seq.T, width="stretch")


# ============================================================================ страница «О проекте»
def load_v2_metrics():
    rows, horizon = [], []
    for name in ["ensemble", "gru", "lstm", "cnn_lstm", "dense", "baseline_histgb"]:
        d = ROOT / "models_v2" / name
        if (d / "metrics.json").exists():
            m = pd.read_json(d / "metrics.json", typ="series")
            rows.append({"name": name, **m.to_dict()})
        if (d / "metrics_by_horizon.csv").exists():
            horizon.append(pd.read_csv(d / "metrics_by_horizon.csv").assign(name=name))
    return pd.DataFrame(rows), (pd.concat(horizon) if horizon else pd.DataFrame())


def page_about():
    hero("Как это работает",
         "FlightDelay AI предсказывает задержку вылета за 1–6 часов до отправления по погоде, "
         "загруженности аэропорта и истории самолёта.")
    k = st.columns(4)
    k[0].markdown(card("Рейсов в обучающих данных", "13,9 млн", "январь 2022 – сентябрь 2026"),
                  unsafe_allow_html=True)
    k[1].markdown(card("Аэропортов", "15", "крупнейшие аэропорты США"), unsafe_allow_html=True)
    k[2].markdown(card("Точность ранжирования (ROC-AUC)", "0,78", "на рейсах 2026 года, которых модель не видела"),
                  unsafe_allow_html=True)
    k[3].markdown(card("Ошибка в минутах (медиана)", "7 мин", "между прогнозом и фактической задержкой"),
                  unsafe_allow_html=True)

    st.subheader("Четыре шага")
    steps = [("1", "Данные", "Расписание и факты вылетов (BTS, Минтранс США) и погода METAR каждый час."),
             ("2", "Признаки", "Окно из 3 последних часов: погода, задержки в аэропорту, очередь, "
                               "где сейчас самолёт. Только то, что известно к моменту прогноза."),
             ("3", "Нейросети", "LSTM, GRU и CNN-LSTM читают окно как последовательность и выдают "
                                "вероятность задержки и ожидаемые минуты."),
             ("4", "Прогноз", "Ансамбль усредняет три сети. Табло обновляется по реальным данным аэропорта.")]
    cols = st.columns(4)
    for col, (n, h, d) in zip(cols, steps):
        col.markdown(f'<div class="fd-step"><div class="n">{n}</div><div class="h">{h}</div>'
                     f'<div class="d">{d}</div></div>', unsafe_allow_html=True)

    met, hor = load_v2_metrics()
    if met.empty:
        return
    st.subheader("Насколько точны модели")
    st.caption("Тестовые данные — январь–сентябрь 2026 года (2,2 млн рейсов), модели их не видели при обучении.")
    met["Модель"] = met["name"].map(lambda n: {"baseline_histgb": "Градиентный бустинг (базовый)"}
                                    .get(n, MODEL_NAMES.get(n, n).replace(" (рекомендуется)", "")))
    met["Тип"] = np.where(met["name"] == "baseline_histgb", "базовая модель", "нейросеть")
    c1, c2 = st.columns(2)
    met["PR-AUC"] = met["cls_pr_auc"].round(3)
    base = alt.Chart(met).encode(
        y=alt.Y("Модель:N", sort=list(met.sort_values("cls_pr_auc", ascending=False)["Модель"]), title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13)),
        x=alt.X("cls_pr_auc:Q", title="PR-AUC (больше — лучше)", scale=alt.Scale(domain=[0, 0.7])))
    bars = (base.mark_bar(cornerRadiusEnd=4, height=22)
            .encode(color=alt.Color("Тип:N", scale=alt.Scale(domain=["нейросеть", "базовая модель"],
                                                             range=["#f5b942", "#5b6b88"]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["Модель", alt.Tooltip("cls_pr_auc:Q", format=".3f", title="PR-AUC")]))
    text = base.mark_text(align="left", dx=6, fontSize=13, color="#e6e9ef").encode(text=alt.Text("PR-AUC:Q", format=".3f"))
    c1.altair_chart((bars + text).properties(height=300, title="Качество распознавания задержек"),
                    width="stretch")
    if not hor.empty:
        h = hor[hor["name"].isin(["ensemble", "baseline_histgb"])].copy()
        h["Модель"] = h["name"].map({"ensemble": "Ансамбль нейросетей", "baseline_histgb": "Базовая модель"})
        lines = (alt.Chart(h).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3)
                 .encode(x=alt.X("horizon:N", title="За сколько часов до вылета", sort=None,
                                 axis=alt.Axis(labelAngle=0, labelFontSize=13)),
                         y=alt.Y("cls_pr_auc:Q", title="PR-AUC", scale=alt.Scale(domain=[0.5, 0.68])),
                         color=alt.Color("Модель:N", scale=alt.Scale(domain=["Ансамбль нейросетей", "Базовая модель"],
                                                                     range=["#f5b942", "#5b6b88"]),
                                         legend=alt.Legend(orient="top", title=None)),
                         tooltip=["Модель", "horizon", alt.Tooltip("cls_pr_auc:Q", format=".3f")])
                 .properties(height=300, title="Чем ближе вылет, тем точнее прогноз"))
        c2.altair_chart(lines, width="stretch")
    st.caption("PR-AUC показывает, насколько хорошо модель находит задержанные рейсы. Если угадывать наугад, "
               "PR-AUC равен доле задержек — 0,25. Наши модели дают 0,61.")

    with st.expander("🔬 Для специалистов: полная таблица метрик"):
        cols = {"Модель": "Модель", "cls_pr_auc": "PR-AUC", "cls_roc_auc": "ROC-AUC", "cls_f1": "F1",
                "cls_precision": "Precision", "cls_recall": "Recall", "reg_mae_min": "MAE, мин",
                "reg_median_ae_min": "Медианная ошибка, мин", "params": "Параметров", "epochs_run": "Эпох"}
        t = met[[c for c in cols if c in met]].rename(columns=cols)
        st.dataframe(t, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in ["PR-AUC", "ROC-AUC", "F1", "Precision", "Recall"]}
                     | {c: st.column_config.NumberColumn(format="%.1f") for c in ["MAE, мин", "Медианная ошибка, мин"]}
                     | {"Параметров": st.column_config.NumberColumn(format="%d"),
                        "Эпох": st.column_config.NumberColumn(format="%d")})
        st.caption("Порог для F1 подобран на валидации (0,25). В интерфейсе уровни риска заданы по самой "
                   "вероятности: модели откалиброваны, и 50 % означает, что задерживается примерно каждый "
                   "второй такой рейс.")
        plots = sorted((ROOT / "results" / "v2" / "plots").glob("*.png"))
        if plots:
            pick = st.selectbox("Графики обучения", plots, format_func=lambda p: p.stem)
            st.image(str(pick), width="stretch")


# ============================================================================ навигация
pg = st.navigation([
    st.Page(page_board, title="Табло", icon="🛫", url_path="board", default=True),
    st.Page(page_check, title="Проверить рейс", icon="🔎", url_path="check"),
    st.Page(page_about, title="О проекте", icon="ℹ️", url_path="about"),
], position="top")
st.logo(str(ROOT / "app" / "logo.svg"), size="large")
pg.run()
