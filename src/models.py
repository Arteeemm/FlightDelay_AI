"""Архитектуры FlightDelay AI (TensorFlow / Keras).

Все модели устроены одинаково, отличается только «временной энкодер»:

  seq (T × F) ──► [LSTM | GRU | Conv1D→LSTM | Flatten→Dense] ──┐
  num (static numeric) ──► Dense ───────────────────────────────┤
  carrier/origin/dest/dow/month/hour ──► Embedding ─────────────┤
                                                                 ▼
                                              Concatenate → Dense(128) → Dense(64)
                                                     │                       │
                                       delay_prob (sigmoid)     delay_minutes (linear, часы)

Функция потерь: L = λ1·BCE(delay_prob) + λ2·Huber(delay_minutes).
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

EMB_DIMS = {"carrier": 4, "origin": 4, "dest": 8, "day_of_week": 3, "dep_hour": 4, "month": 3}


def _temporal_encoder(kind, x, units=64, dropout=0.2):
    if kind == "lstm":
        x = layers.LSTM(units, return_sequences=True, name="lstm_1")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.LSTM(units // 2, name="lstm_2")(x)
    elif kind == "gru":
        x = layers.GRU(units, return_sequences=True, name="gru_1")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.GRU(units // 2, name="gru_2")(x)
    elif kind == "cnn_lstm":
        # при 3 часовых шагах пулинг уничтожил бы временное измерение -> без MaxPooling,
        # kernel_size=2 «видит» изменение между соседними часами (тренд погоды/загрузки)
        x = layers.Conv1D(units, kernel_size=2, padding="causal", activation="relu", name="conv_1")(x)
        x = layers.Conv1D(units, kernel_size=2, padding="causal", activation="relu", name="conv_2")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.LSTM(units // 2, name="lstm")(x)
    elif kind == "dense":  # нерекуррентный контроль: та же сеть, но последовательность «сплющена»
        x = layers.Flatten()(x)
        x = layers.Dense(units, activation="relu", name="seq_dense")(x)
    else:
        raise ValueError(kind)
    return layers.Dropout(dropout)(x)


def build_model(kind, seq_steps, n_seq_features, n_num, vocab_sizes,
                units=64, dropout=0.2, lr=1e-3, loss_weights=(1.0, 0.5)):
    seq_in = keras.Input((seq_steps, n_seq_features), name="seq")
    num_in = keras.Input((n_num,), name="num")
    cat_ins, cat_vecs = [], []
    for c, size in vocab_sizes.items():
        inp = keras.Input((1,), dtype="int32", name=c)
        cat_ins.append(inp)
        cat_vecs.append(layers.Flatten()(layers.Embedding(size, EMB_DIMS.get(c, 4), name=f"emb_{c}")(inp)))

    t = _temporal_encoder(kind, seq_in, units, dropout)
    s = layers.Dense(64, activation="relu", name="static_dense")(
        layers.Concatenate(name="static_concat")([num_in] + cat_vecs))

    h = layers.Concatenate(name="fusion")([t, s])
    h = layers.Dense(128, name="shared_1")(h)
    h = layers.BatchNormalization()(h)
    h = layers.Activation("relu")(h)
    h = layers.Dropout(dropout)(h)
    h = layers.Dense(64, activation="relu", name="shared_2")(h)

    out_cls = layers.Dense(1, activation="sigmoid", name="delay_prob")(h)
    out_reg = layers.Dense(1, activation="linear", name="delay_minutes")(h)

    model = keras.Model([seq_in, num_in] + cat_ins, [out_cls, out_reg], name=f"flightdelay_{kind}")
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss={"delay_prob": keras.losses.BinaryCrossentropy(),
              "delay_minutes": keras.losses.Huber(delta=1.0)},
        loss_weights={"delay_prob": loss_weights[0], "delay_minutes": loss_weights[1]},
        metrics={"delay_prob": [keras.metrics.AUC(name="roc_auc"),
                                keras.metrics.AUC(curve="PR", name="pr_auc")],
                 "delay_minutes": [keras.metrics.MeanAbsoluteError(name="mae_h")]},
    )
    return model
