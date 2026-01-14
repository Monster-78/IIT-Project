from regex import T
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.utils import register_keras_serializable
import streamlit as st
import pandas as pd
import numpy as np
import json, joblib
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

from train_utils import plot_forecast_plotly


# =========================================================
# Page setup
# =========================================================
st.set_page_config(page_title="Probabilistic Time Series Forecasting", layout="wide")
st.title("📈 Future Consumption Forecasting Dashboard")
st.caption("Clear, risk-aware view of upcoming consumption behaviour")
st.subheader("Upload your time series data to generate forecasts using a pretrained deep learning model.")
st.sidebar.markdown(

    """
    ## About
    This app uses a pretrained deep learning model to provide probabilistic forecasts for time series data.
    
    **Instructions:**
    1. Upload a CSV file containing your time series data.
    2. Select the date and target columns.
    3. View the forecast summary, KPIs, and visualizations.
    
    **Developed by:** Arjun Singh
    """
)
# =========================================================
# Load pretrained assets
# =========================================================
model = tf.keras.models.load_model("model.keras", compile=False)
scaler = joblib.load("scaler.pkl")

with open("model_meta.json") as f:
    meta = json.load(f)

LOOKBACK = meta["lookback"]
HORIZON = meta["horizon"]


# =========================================================
# Upload CSV
# =========================================================
file = st.file_uploader("📂 Upload Time Series CSV File", type=["csv"])

if file:
    df = pd.read_csv(file)
    st.subheader("🔍 Data Preview")
    st.dataframe(df.head())

    date_col = st.selectbox("Select Date Column", df.columns)
    target_col = st.selectbox("Select Target Column", df.columns)

    # -----------------------------------------------------
    # Preprocessing
    # -----------------------------------------------------
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    df[target_col] = df[target_col].ffill().bfill()

    st.info("✅ Using pretrained deep learning model for forecasting")

    # -----------------------------------------------------
    # Forecast
    # -----------------------------------------------------
    try:
        data_s = scaler.transform(df[[target_col]])
        last = data_s[-LOOKBACK:].reshape(1, LOOKBACK, 1)

        q10, q50, q90 = model.predict(last)

        future_dates = pd.date_range(
            start=df[date_col].iloc[-1] + pd.Timedelta(days=1),
            periods=HORIZON,
            freq="D"
        )

        forecast = pd.DataFrame({
            "Low (10%)": scaler.inverse_transform(q10.reshape(-1, 1)).flatten(),
            "Mid (50%)": scaler.inverse_transform(q50.reshape(-1, 1)).flatten(),
            "High (90%)": scaler.inverse_transform(q90.reshape(-1, 1)).flatten(),
        }, index=future_dates)

        # -----------------------------------------------------
        # History (for visualization)
        # -----------------------------------------------------
        history_window = 200
        history = df.iloc[-history_window:][[date_col, target_col]]
        history = history.set_index(date_col)[target_col]

        # =====================================================
        # KPI CALCULATIONS
        # =====================================================
        last_actual = history.iloc[-1]
        avg_forecast = forecast["Mid (50%)"].mean()
        final_forecast = forecast["Mid (50%)"].iloc[-1]

        change = final_forecast - last_actual
        percent_change = (change / last_actual) * 100

        uncertainty = (
            forecast["High (90%)"] - forecast["Low (10%)"]
        ).mean()

        # =====================================================
        # KPI CARDS
        # =====================================================
        st.markdown("## 📌 Forecast Summary")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "🕒 Last Recorded Consumption",
                f"{last_actual:.2f}"
            )

        with col2:
            st.metric(
                "🔮 Avg Forecast (Next Days)",
                f"{avg_forecast:.2f}",
                delta=f"{avg_forecast - last_actual:.2f}"
            )

        with col3:
            st.metric(
                "⚡ Expected Net Change",
                f"{change:.2f}",
                delta=f"{percent_change:.1f}%"
            )

        with col4:
            st.metric(
                "🌊 Forecast Uncertainty",
                f"±{uncertainty/2:.2f}"
            )

        st.caption(
            "✨ KPIs summarize the expected future consumption and associated uncertainty."
        )

        # =====================================================
        # EMOTIONAL INSIGHT (HUMAN LANGUAGE)
        # =====================================================
        if change > 0:
            st.success(
                f"⚡ **Consumption is expected to rise in the coming days**\n\n"
                f"📊 Forecast suggests an increase of **{change:.2f} units "
                f"({percent_change:.1f}%)** over the next **{HORIZON} days**.\n\n"
                f"🔮 This points to **higher energy demand** ahead."
            )
        else:
            st.info(
                f"🌿 **Consumption is likely to ease in the coming days**\n\n"
                f"📉 Forecast indicates a reduction of **{abs(change):.2f} units "
                f"({abs(percent_change):.1f}%)** over the next **{HORIZON} days**.\n\n"
                f"🧊 This reflects a phase of **lower operational load**."
            )

        # =====================================================
        # FORECAST TABLE
        # =====================================================
        st.subheader("🔮 Forecast Table")
        st.dataframe(forecast)

        # =====================================================
        # VISUALIZATION
        # =====================================================
        st.subheader("📊 Historical vs Future Forecast")

        fig = plot_forecast_plotly(
            history=history,
            forecast_df=forecast,
            title="🔮 Clear View of Future Consumption with Risk Awareness"
        )
        split_date = pd.to_datetime(
        df[date_col].iloc[int(0.8 * len(df))]
    )

        # Mark present time
        fig.add_vline(
        x=split_date,
        line_dash="dash",
        line_color="red"
    )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "💡 Shaded region represents uncertainty (10–90%), while the red line "
            "shows the most likely future consumption path."
        )
    except Exception as e:
        st.error(f"Error in forecasting: {e}")