# Airbnb Rental Price Prediction

An end-to-end machine learning project that predicts Airbnb rental prices from listing features and serves predictions through a Streamlit web app.

## Live Deployment

Hugging Face Space: https://huggingface.co/spaces/eyosiasaiml/AirBnbRentalPredictionApp

## Project Overview

This repository contains:
- Data analysis and model development in a Jupyter notebook
- Model training and comparison (Random Forest and XGBoost)
- A serialized best model for inference
- A Streamlit app for interactive predictions
- Docker assets for containerized deployment

The app predicts `log_price` and converts it back to dollar price using exponentiation at inference time.

## Repository Structure

- `MLS_Rental_Property_Price_Prediction_Streamlit_Notebook.ipynb`: EDA, preprocessing, training, tuning, evaluation, and model export
- `Airbnb.csv`: dataset used for training and analysis
- `deployment_files/app.py`: Streamlit inference app
- `deployment_files/rental_price_prediction_model_v1_0.joblib`: trained model pipeline
- `deployment_files/requirements.txt`: deployment dependencies
- `deployment_files/Dockerfile`: container setup for the app
- `pyproject.toml`: project metadata and dependencies

## Tech Stack

- Python 3.12 (local project)
- pandas, numpy, scikit-learn, xgboost, joblib
- streamlit

## Local Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r deployment_files/requirements.txt
```

If you want notebook/analysis dependencies too, install from `pyproject.toml` (for example with `uv sync` or equivalent).

## Run the Streamlit App

From the project root:

```bash
cd deployment_files
streamlit run app.py
```

The app will open locally (default `http://localhost:8501`).

## Docker Run

From `deployment_files`:

```bash
docker build -t airbnb-price-app .
docker run -p 8501:8501 airbnb-price-app
```

Then open `http://localhost:8501`.

## Model Inputs Used by the App

- `room_type`
- `accommodates`
- `bathrooms`
- `cancellation_policy`
- `cleaning_fee`
- `instant_bookable`
- `review_scores_rating`
- `bedrooms`
- `beds`

## Notes

- `README.md` was previously empty and is now initialized.
- The training notebook indicates the tuned XGBoost pipeline was selected and serialized for deployment.
