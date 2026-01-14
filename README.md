# 📈 Probabilistic Time Series Forecasting Using Deep Learning

**👨‍🎓 Student:** Arjun Singh  
**📘 Module:** AI Applications – Individual Project  
**📊 Track:** AI for Market Trend Analysis (Consumption Demand Case Study)

---

## 🚀 Project Overview

This project implements a **deep learning–based probabilistic time series forecasting system** using:

- 🧠 **CNN** – Local pattern extraction  
- 🔁 **LSTM** – Temporal dependency learning  
- 🎯 **Attention** – Focus on important time steps  
- 📐 **Quantile Regression** – Uncertainty-aware forecasting  

Instead of predicting a single value, the system predicts:

- 🔽 **10% Quantile** (Lower bound)  
- 🔹 **50% Quantile** (Median forecast)  
- 🔼 **90% Quantile** (Upper bound)  

This provides a **risk-aware forecast range** rather than a single point estimate.

✨ The project also includes an **interactive Streamlit dashboard** for visualization and analysis.


## 📂 Repository Structure

    ├── Final_Submission.ipynb # Main project notebook (Primary evaluation artifact)
    
    ├── run.py # Streamlit application (dashboard)
    
    ├── model.keras # Trained deep learning model
    
    ├── scaler.pkl # Fitted MinMaxScaler
    
    ├── model_meta.json # Model metadata
    
    ├── README.md # Project documentation

## 🧠 Key Features

- ✅ End-to-end time series forecasting pipeline  
- 🤖 CNN + LSTM + Attention deep learning model  
- 📊 Probabilistic forecasting using quantile regression  
- 📏 MAE & RMSE evaluation on test set  
- 📉 Actual vs Predicted visualization  
- 🖥️ Interactive Streamlit dashboard with:
  - KPI summary cards  
  - Forecast table  
  - Uncertainty-aware forecast plot  

## 📊 Dataset

- 📁 Industrial energy consumption time series dataset  
- Columns:
  - `TxnDate` → Date  
  - `Consumption` → Target  

### 🔧 Preprocessing Steps

- Sorting by date  
- Handling missing values  
- Scaling using MinMaxScaler  
- Train / Validation / Test split  
- Sliding window sequence generation  

## 🏗️ Model Architecture

- ⏳ Input: Last **60** time steps  
- 🧠 CNN: Extracts local patterns  
- 🔁 LSTM: Learns long-term dependencies  
- 🎯 Attention: Focuses on important steps  
- 📤 Output:
  - 10%, 50%, 90% quantiles  
  - 7-day forecast horizon  

## 📈 Evaluation

### 📏 Metrics Used

- Mean Absolute Error (MAE)  
- Root Mean Squared Error (RMSE)  

### 📌 Observations

- ✔️ Follows overall trend well  
- ✔️ Performs better on smooth regions  
- ⚠️ Slightly weaker on sudden spikes (small dataset)

## 🚀 How to Run the Project

### 🔹 1. Run the Notebook (Training + Evaluation)

Open and run:

Final_Submission.ipynb

in **Jupyter Notebook** or **Google Colab**.

This will:

- Load data  
- Train the model  
- Evaluate performance  
- Generate plots  
- Save model artifacts  

### 🔹 2. Run the Streamlit Dashboard

### 📦 Install dependencies:

pip install streamlit tensorflow scikit-learn pandas numpy plotly matplotlib
▶️ Run app:

streamlit run run.py
🖱️ Then:
Upload your CSV file

Select date & target column

View forecasts, KPIs & interactive plots

⚖️ Ethical Considerations
⚠️ Dataset is limited in size and scope

🧭 Forecasts should be used as decision support, not absolute truth

👨‍⚕️ Human supervision is required for critical systems

🏁 Conclusion
This project demonstrates a practical, end-to-end, uncertainty-aware deep learning forecasting system suitable for real-world demand and consumption trend analysis.

🔮 Future Scope
📊 Multi-series forecasting

🌐 Live data integration

🔁 Automatic retraining

☁️ Cloud deployment & API integration

🤖 AI Usage Disclosure
ChatGPT was used for:
Documentation guidance

Gamma / Genspark were used for:

Preparing presentation slides

🛠️ Tech Stack
🐍 Python

🧠 TensorFlow / Keras

📦 NumPy, Pandas, Scikit-learn

📊 Matplotlib, Plotly

🖥️ Streamlit
