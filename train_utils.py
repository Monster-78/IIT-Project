
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, LSTM, Dense, Dropout, Attention
import plotly.graph_objects as go


# -------------------------------
# Sequence maker
# -------------------------------
def make_seq(data, lookback=60, horizon=7):
    X, y = [], []
    for i in range(lookback, len(data) - horizon):
        X.append(data[i - lookback:i])
        y.append(data[i:i + horizon])
    return np.array(X), np.array(y)


# -------------------------------
# Quantile loss
# -------------------------------
def quantile_loss(q):
    def loss(y_true, y_pred):
        e = y_true - y_pred
        return tf.reduce_mean(tf.maximum(q * e, (q - 1) * e))
    return loss


# -------------------------------
# Model (UNCHANGED)
# -------------------------------
def build_model(lookback, horizon):
    inp = Input(shape=(lookback, 1))

    x = Conv1D(64, 3, activation="relu")(inp)
    x = Dropout(0.2)(x)

    x = LSTM(64, return_sequences=True)(x)
    x = LSTM(32, return_sequences=True)(x)

    attn = Attention()([x, x])
    x = tf.reduce_mean(attn, axis=1)

    q10 = Dense(horizon, name="q10")(x)
    q50 = Dense(horizon, name="q50")(x)
    q90 = Dense(horizon, name="q90")(x)

    model = Model(inp, [q10, q50, q90])
    model.compile(
        optimizer="adam",
        loss={
            "q10": quantile_loss(0.1),
            "q50": quantile_loss(0.5),
            "q90": quantile_loss(0.9),
        },
    )
    return model


# -------------------------------
# Forecast Plot (History + Future)
# -------------------------------
def plot_forecast_plotly(history, forecast_df, title="Time Series Forecast"):
    """
    history: pandas Series (indexed by date)
    forecast_df: DataFrame with index = future dates
                 columns = Low (10%), Mid (50%), High (90%)
    """

    fig = go.Figure()

    # 🔵 Historical data
    fig.add_trace(go.Scatter(
        x=history.index,
        y=history.values,
        mode="lines",
        name="History",
        line=dict(width=2)
    ))

    # 🔴 Median forecast
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df["Mid (50%)"],
        mode="lines+markers",
        name="Forecast (Median)",
        line=dict(width=3)
    ))

    # 🟦 Upper bound
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df["High (90%)"],
        mode="lines",
        name="Upper (90%)",
        line=dict(width=0),
        showlegend=False
    ))

    # 🟦 Lower bound + fill
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df["Low (10%)"],
        mode="lines",
        name="Confidence Interval (10–90%)",
        fill="tonexty",
        line=dict(width=0),
        fillcolor="rgba(0,100,255,0.25)"
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode="x unified",
        template="plotly_white"
    )

    return fig
