# 🧠Foresight AI
Intelligent Inventory Forecasting & Risk Analytics Platform

A production-ready inventory analytics platform that generates synthetic retail data, performs automated data processing, forecasts product demand, identifies inventory risks, and delivers actionable insights through an interactive dashboard and REST API.

✨ **Key Features**
# Data Engineering
Synthetic inventory data generation
Automated preprocessing pipeline
Data validation
Feature engineering
Analysis-ready datasets

# Forecasting
SKU-level demand forecasting
Rolling backtesting
Forecast performance metrics
Weekly demand prediction

# Inventory Intelligence
Stockout risk detection
Overstock analysis
Days of cover calculation
Inventory health scoring
Risk prioritization

# Analytics Dashboard
Executive KPI dashboard
Interactive charts
Forecast visualization
Inventory insights
Risk monitoring
Downloadable reports

# REST API
Forecast endpoints
Risk endpoints
Summary endpoints
Interactive Swagger documentation

# 🏗 Architecture

                 Synthetic Data
                        │
                        ▼
               Data Processing Pipeline
                        │
                        ▼
              Feature Engineering
                        │
                        ▼
             Forecasting Engine
                        │
                        ▼
            Inventory Risk Engine
                        │
         ┌──────────────┴──────────────┐
         ▼                             ▼
 Streamlit Dashboard            FastAPI Service


# 📂 Project Structure

foresight/
│
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── reports/
├── service/
├── src/
├── README.md
└── requirements.txt


# 🛠 Technology Stack

| Category         | Technologies                  |
| ---------------- | ----------------------------- |
| Language         | Python                        |
| Data Processing  | Pandas, NumPy                 |
| Machine Learning | Scikit-learn                  |
| Forecasting      | Time Series                   |
| Visualization    | Plotly, Matplotlib, Streamlit |
| API              | FastAPI, Uvicorn              |

# 🚀 Getting Started
git clone https://github.com/vs99230/foresight.git
cd foresight

# Install Dependencies
pip install -r requirements.txt

# ▶ Running the Project
python src/generate_data.py

**Run preprocessing pipeline**
python src/pipeline.py

**Generate inventory risk report**
python src/risk.py

**Launch dashboard**
streamlit run app/app.py

**Start API**
python -m uvicorn service.main:app --reload --port 8001

# 📊 Dashboard Highlights
Executive Summary
KPI Cards
Forecast Analytics
Inventory Health
Risk Distribution
High-Risk SKU Analysis
Interactive Filters
Download Center

# 🌐 API
| Endpoint    | Description           |
| ----------- | --------------------- |
| `/`         | API Status            |
| `/docs`     | Swagger Documentation |
| `/forecast` | Demand Forecast       |
| `/risk`     | Inventory Risk        |
| `/summary`  | Dashboard Summary     |

# 📈 Project Workflow

Generate Data
      │
      ▼
Preprocessing
      │
      ▼
Exploratory Analysis
      │
      ▼
Forecast Model
      │
      ▼
Risk Analysis
      │
      ▼
Dashboard & API

# 📌 Future Enhancements
Prophet / LightGBM forecasting
Deep learning models
Docker deployment
PostgreSQL integration
Authentication
CI/CD pipeline
Cloud deployment

# 👨‍💻 Author
Vaibhav Singh

B.Tech – Computer Science & Engineering

# 📄 License
This project is intended for educational, research, and internship purposes.