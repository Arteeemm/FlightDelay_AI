"""Генерирует notebooks/09_v2_training.ipynb (обучение моделей v2 в Google Colab).

Отдельный генератор, чтобы не перезаписывать выполненные ноутбуки 01–04.
    python tools/make_notebook_v2.py
"""
import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "tools" / "make_notebooks.py").read_text(encoding="utf-8")
SETUP = re.search(r"SETUP = '''(.*?)'''", src, re.S).group(1)


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


cells = [
    md("""
# 09. Модели v2: 2022–2026, прогноз за 1–6 ч до вылета

**Что нового по сравнению с 05–08**

| | v1 (ноутбуки 05–08) | v2 (этот ноутбук) |
|---|---|---|
| Период | 2023 год | январь 2022 – сентябрь 2026 |
| Рейсов | 2,9 млн | ~13 млн |
| Горизонт прогноза | ровно 3 ч | любой от 1 до 6 ч (признак `horizon_h`) |
| Тест | ноябрь–декабрь 2023 | январь–сентябрь 2026 (самые свежие данные) |
| Новые признаки | — | задержки своей авиакомпании за 3 ч, месяц, минуты после конца окна |
| Предыдущий рейс борта | время вылета в чужом часовом поясе (утечка у ~4 % рейсов) | исправлено: всё в местном времени нашего аэропорта |
| Данные в памяти | всё в ОЗУ | на диске (memmap), в ОЗУ — только батчи |

**Как устроено обучение.** Датасет хранится на диске в виде массивов `.npy`. Генератор
(`keras.utils.PyDataset`) читает с диска подряд идущий блок строк (строки train перемешаны заранее)
и собирает для него окно «3 часа × 26 признаков» из почасовой сетки. Расход ОЗУ — 2–3 ГБ
независимо от размера датасета.
"""),
    code(SETUP),
    code('''import tensorflow as tf
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))'''),
    md("""
## 1. Копируем массивы на локальный диск Colab

Чтение с Google Drive медленное, поэтому массивы (~1,6 ГБ) один раз копируются на диск виртуальной
машины (`/content`, 112 ГБ). Читаются они оттуда через memmap — в ОЗУ не загружаются.
"""),
    code('''import shutil, zipfile, time
LOCAL = "/content/fd_arrays" if IN_COLAB else os.path.join(PROJECT_DIR, "data/processed_v2/arrays")
if IN_COLAB and not os.path.exists(os.path.join(LOCAL, "info.json")):
    t0 = time.time()
    z = os.path.join(PROJECT_DIR, "data/processed_v2/arrays.zip")
    if os.path.exists(z):
        zipfile.ZipFile(z).extractall(LOCAL)
    else:
        shutil.copytree(os.path.join(PROJECT_DIR, "data/processed_v2/arrays"), LOCAL)
    print(f"скопировано за {time.time() - t0:.0f} с")
!du -sh {LOCAL}
!free -h | head -2'''),
    code('''import train_v2 as T
T.MODELS.mkdir(parents=True, exist_ok=True)
data = T.Data(arrays=LOCAL)
!free -h | head -2'''),
    md("""
## 2. Обучение нейросетей

Одна эпоха — проход по ~10 млн рейсов. EarlyStopping (patience 3) останавливает обучение, когда
`val_loss` перестаёт улучшаться, и возвращает лучшие веса. Каждая модель сразу сохраняется на Drive
в `models_v2/<имя>/`, поэтому при обрыве сессии готовые модели не теряются: ячейку можно перезапустить,
уже обученные модели будут пропущены.

Для быстрой проверки можно поставить `SAMPLE = 0.1` (10 % train).
"""),
    code('''SAMPLE = 1.0          # доля train; 0.1 — быстрый прогон
EPOCHS = 15
if SAMPLE < 1:
    data = T.Data(arrays=LOCAL, sample=SAMPLE)

results = {}
for kind in ["gru", "lstm", "cnn_lstm", "dense"]:
    if (T.MODELS / kind / "metrics.json").exists():
        print(kind, "— уже обучена, пропускаю"); continue
    print("=" * 30, kind, "=" * 30)
    results[kind] = T.train(kind, data, epochs=EPOCHS, batch=4096, units=64, verbose=2)'''),
    md("## 3. Ансамбль и базовая модель"),
    code('''if not (T.MODELS / "ensemble" / "metrics.json").exists():
    T.ensemble(["gru", "lstm", "cnn_lstm"], data)
if not (T.MODELS / "baseline_histgb" / "metrics.json").exists():
    T.baselines(data, n_train=1_000_000)'''),
    md("## 4. Сравнение"),
    code('''cmp = T.comparison_table()
cols = ["model", "cls_pr_auc", "cls_roc_auc", "cls_f1", "cls_precision", "cls_recall",
        "reg_mae_min", "reg_rmse_min", "reg_r2", "params", "train_time_s", "epochs_run"]
cmp[[c for c in cols if c in cmp]].round(4)'''),
    code('''# качество в зависимости от горизонта прогноза
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for name in ["ensemble", "gru", "lstm", "cnn_lstm", "dense", "baseline_histgb"]:
    p = T.MODELS / name / "metrics_by_horizon.csv"
    if not p.exists(): continue
    h = pd.read_csv(p)
    ax[0].plot(h["horizon"], h["cls_pr_auc"], marker="o", label=name)
    ax[1].plot(h["horizon"], h["reg_mae_min"], marker="o", label=name)
ax[0].set_title("PR-AUC по горизонту прогноза"); ax[1].set_title("MAE, мин, по горизонту прогноза")
for a in ax: a.grid(alpha=.3); a.set_xlabel("за сколько часов до вылета"); a.legend()
fig.tight_layout(); (T.RESULTS / "plots").mkdir(parents=True, exist_ok=True)
fig.savefig(T.RESULTS / "plots" / "by_horizon.png", dpi=120); plt.show()'''),
    md("""
**Известен ли борт.** На реальном табло за 1–6 ч до вылета регистрация самолёта известна лишь у
части рейсов, поэтому в половине обучающих примеров данные о предыдущем рейсе борта скрыты
(`tail_known = 0`). Ниже — качество отдельно для обоих случаев.
"""),
    code('''rows = []
for name in ["ensemble", "gru", "lstm", "cnn_lstm", "dense", "baseline_histgb"]:
    p = T.MODELS / name / "metrics_by_tail.csv"
    if p.exists():
        rows.append(pd.read_csv(p).assign(model=name))
pd.concat(rows)[["model", "tail_known", "n", "cls_pr_auc", "cls_roc_auc", "reg_mae_min"]].round(4)'''),
    code('''from IPython.display import Image, display
for p in sorted((T.RESULTS / "plots").glob("*_training.png")):
    display(Image(str(p)))'''),
    md("""
## 5. Что скачать на компьютер

Для интерфейса (вкладка «Онлайн-табло») нужна папка `models_v2` целиком. Её можно скачать с Drive
(правой кнопкой → «Скачать») и распаковать в корень проекта. Графики и таблицы — в `results/v2`.
"""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "accelerator": "GPU", "colab": {"provenance": []}}
nbf.write(nb, ROOT / "notebooks" / "09_v2_training.ipynb")
print("written 09_v2_training.ipynb")
