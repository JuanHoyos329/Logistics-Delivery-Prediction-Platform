# Logistics Delivery Prediction System

## Overview

This project is an end-to-end machine learning solution designed to predict delivery delays in logistics operations within Cali, Colombia. The system integrates data preprocessing (ETL), predictive models, a REST API, and an interactive dashboard to support operational decision-making.

The solution was developed following a complete data science workflow, including exploratory data analysis, feature engineering, model training, model deployment, and data visualization.

## Key Features

- Delivery delay prediction using machine learning models.
- Automated ETL pipeline for data cleaning and transformation.
- REST API built with FastAPI for real-time predictions.
- Interactive dashboard developed with Streamlit.
- Batch prediction through Excel file uploads.
- Individual prediction endpoint for single delivery requests.

---

# Project Structure

```text
IA/
├── README.md
├── requirements.txt
├── EDA.ipynb
├── ETL.ipynb
├── Modelos/
│   ├── liner_regression.ipynb
│   ├── classification_model.ipynb
│   ├── regression_model.ipynb
│   └── modelo_entrenado/
└── API/
    ├── app.py
    └── api.py
```

---

# Project Architecture

The application is composed of four main components:

## Data Analysis

`EDA.ipynb`

Performs exploratory data analysis to understand delivery behavior, identify patterns, detect missing values, and analyze feature relationships.

## Data Processing

`ETL.ipynb`

Implements the complete data preprocessing pipeline, including:

- Data cleaning
- Missing value handling
- Feature engineering
- Variable transformation
- Dataset preparation for model training

## Machine Learning Models

Three predictive models were developed and evaluated:

| Model | Purpose |
|--------|---------|
| Linear Regression | Delivery time estimation |
| Logistic Regression | Delay classification |
| Random Forest | Delay prediction with confidence score |

The trained models are serialized and stored in:

```
Modelos/modelo_entrenado/
```

## Deployment

### FastAPI Backend

Provides REST endpoints for prediction services.

Available endpoints:

- `/predecir`
  - Predicts the outcome of a single delivery.

- `/predecir_excel`
  - Processes an Excel file containing multiple delivery records and returns batch predictions.

Example request:

```json
POST /predecir

{
    "zona": "580",
    "ciudad": "CALI (VALLE)",
    "transportador": "ABD123",
    "hora_recibo": 14,
    "dia_semana": 2,
    "mes": 6
}
```

### Streamlit Dashboard

The user interface provides two operational modules:

**Batch Prediction**

- Upload Excel files
- Automatic ETL execution
- Batch prediction
- Performance metrics
- Delivery status summary

**Single Prediction**

Interactive form allowing users to estimate the delivery outcome for a single order.

---

# Machine Learning Features

The prediction models use the following variables:

- Logistics zone
- Destination city
- Carrier
- Receiving hour
- Day of the week
- Month

---

# Data Flow

```text
Excel File
      │
      ▼
Streamlit Interface
      │
      ▼
FastAPI
      │
      ▼
ETL Pipeline
      │
      ▼
Machine Learning Models
      │
      ▼
Prediction Results
      │
      ▼
Interactive Dashboard
```

---

# Installation

## Requirements

- Python 3.11
- pip

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the backend:

```bash
python -m uvicorn api:app --reload
```

Run the frontend:

```bash
python -m streamlit run API/app.py
```

The application will be available at:

```
http://localhost:8501
```

---

# Environment Variables

Optional configuration through a `.env` file:

```text
API_URL=http://localhost:8000
STREAMLIT_PORT=8501
```

---

# Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| API | FastAPI, Uvicorn |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Data Source | Excel |

---

# Authors

**Juan Andrés Hoyos Rodríguez**

**Miguel David Arroyo Díaz**

Artificial Intelligence Project

June 2026
