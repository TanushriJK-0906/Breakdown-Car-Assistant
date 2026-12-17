
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)


# ==========================================
# FILE PATHS AND SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "cleaned_vehicle_complaints.csv"

MODEL_PATH = BASE_DIR / "vehicle_complaint_model.pkl"

FUTURE_PATH = BASE_DIR / "future_complaint_predictions.csv"

METRICS_PATH = BASE_DIR / "prediction_model_metrics.csv"

GRAPH_PATH = BASE_DIR / "complaint_prediction_graph.png"

RECURSIVE_GRAPH_PATH = BASE_DIR / "recursive_validation_graph.png"

FORECAST_MONTHS = 12


# ==========================================
# LOAD AND PREPARE DATA
# ==========================================

def load_monthly_data():

    print("\nLoading vehicle complaint dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH, low_memory=False)

    if "LDATE" not in df.columns:
        raise ValueError("LDATE column is missing.")

    df["LDATE"] = pd.to_datetime(
        df["LDATE"],
        errors="coerce"
    )

    df = df.dropna(subset=["LDATE"])

    df["month"] = df["LDATE"].dt.to_period("M")

    monthly = df.groupby("month").size()

    complete_months = pd.period_range(
        start=monthly.index.min(),
        end=monthly.index.max(),
        freq="M"
    )

    monthly = monthly.reindex(
        complete_months,
        fill_value=0
    )

    monthly.index = monthly.index.to_timestamp()

    monthly.name = "complaints"

    print("Dataset loaded successfully.")
    print("Total monthly observations:", len(monthly))
    print("First month:", monthly.index.min().strftime("%Y-%m"))
    print("Last month:", monthly.index.max().strftime("%Y-%m"))

    return monthly


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def create_features(history, target_date, start_year):

    history = list(history)

    features = {
        "year_index": target_date.year - start_year,
        "month": target_date.month,
        "quarter": target_date.quarter,

        "month_sin": np.sin(
            2 * np.pi * target_date.month / 12
        ),

        "month_cos": np.cos(
            2 * np.pi * target_date.month / 12
        ),

        "lag_1": history[-1],
        "lag_2": history[-2],
        "lag_3": history[-3],
        "lag_6": history[-6],
        "lag_12": history[-12],

        "rolling_mean_3": np.mean(history[-3:]),
        "rolling_mean_6": np.mean(history[-6:]),
        "rolling_mean_12": np.mean(history[-12:])
    }

    return features


# ==========================================
# CREATE SUPERVISED DATASET
# ==========================================

def prepare_training_data(monthly):

    records = []

    values = monthly.values
    dates = monthly.index

    start_year = dates[0].year

    for i in range(12, len(values)):

        history = values[:i]

        features = create_features(
            history,
            dates[i],
            start_year
        )

        features["target"] = values[i]

        records.append(features)

    supervised = pd.DataFrame(records)

    X = supervised.drop(columns=["target"])
    y = supervised["target"]

    return X, y, start_year


# ==========================================
# MODEL CREATION
# ==========================================

def create_model():

    return RandomForestRegressor(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )


# ==========================================
# RECURSIVE PREDICTION
# ==========================================

def recursive_forecast(model, initial_history, forecast_dates, start_year):

    history = list(initial_history)

    predictions = []

    for date in forecast_dates:

        features = create_features(
            history,
            date,
            start_year
        )

        input_data = pd.DataFrame([features])

        prediction = model.predict(input_data)[0]

        prediction = max(0, prediction)

        predictions.append(prediction)

        # Use the prediction as input for the next month.
        history.append(prediction)

    return predictions


# ==========================================
# METRIC CALCULATION
# ==========================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mape = mean_absolute_percentage_error(
        actual,
        predicted
    ) * 100

    return mae, rmse, mape


# ==========================================
# RECURSIVE 12-MONTH VALIDATION
# ==========================================

def validate_recursive_forecast(monthly, start_year):

    print("\n" + "=" * 60)
    print("RECURSIVE 12-MONTH VALIDATION")
    print("=" * 60)

    if len(monthly) < 48:
        raise ValueError(
            "At least 48 monthly observations are required "
            "for this validation."
        )

    # Train using data up to December 2023.
    training_history = monthly.iloc[:-12]

    # The final 12 months are used for validation.
    actual_2024 = monthly.iloc[-12:]

    X_train, y_train, _ = prepare_training_data(
        training_history
    )

    model = create_model()

    model.fit(X_train, y_train)

    print("\nTraining period:")
    print(
        training_history.index[0].strftime("%Y-%m"),
        "to",
        training_history.index[-1].strftime("%Y-%m")
    )

    print("\nValidation period:")
    print(
        actual_2024.index[0].strftime("%Y-%m"),
        "to",
        actual_2024.index[-1].strftime("%Y-%m")
    )

    # Predict each validation month recursively.
    # Do not use actual 2024 values as later inputs.
    predictions = recursive_forecast(
        model,
        training_history.values,
        actual_2024.index,
        start_year
    )

    # Previous-year baseline.
    baseline = training_history.iloc[-12:].values

    mae, rmse, mape = calculate_metrics(
        actual_2024.values,
        predictions
    )

    baseline_mae, baseline_rmse, baseline_mape = calculate_metrics(
        actual_2024.values,
        baseline
    )

    print("\nRecursive Random Forest Results:")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")

    print("\nPrevious-Year Baseline Results:")
    print(f"MAE:  {baseline_mae:.2f}")
    print(f"RMSE: {baseline_rmse:.2f}")
    print(f"MAPE: {baseline_mape:.2f}%")

    comparison = pd.DataFrame({
        "month": actual_2024.index.strftime("%Y-%m"),
        "actual_complaints": actual_2024.values,
        "recursive_predicted_complaints": predictions,
        "previous_year_baseline": baseline
    })

    print("\nMonthly Recursive Validation:")
    print(comparison.to_string(index=False))

    # Save validation graph.
    plt.figure(figsize=(12, 6))

    plt.plot(
        actual_2024.index,
        actual_2024.values,
        marker="o",
        label="Actual Complaints"
    )

    plt.plot(
        actual_2024.index,
        predictions,
        marker="s",
        label="Recursive Random Forest"
    )

    plt.plot(
        actual_2024.index,
        baseline,
        marker="^",
        label="Previous-Year Baseline"
    )

    plt.title("Recursive 12-Month Complaint Prediction Validation")
    plt.xlabel("Month")
    plt.ylabel("Number of Complaints")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(RECURSIVE_GRAPH_PATH, dpi=300)
    plt.close()

    print("\nRecursive validation graph saved.")

    return {
        "recursive_mae": mae,
        "recursive_rmse": rmse,
        "recursive_mape": mape,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "baseline_mape": baseline_mape
    }


# ==========================================
# ONE-STEP-AHEAD TESTING
# ==========================================

def one_step_validation(monthly, start_year):

    print("\n" + "=" * 60)
    print("ONE-STEP-AHEAD MODEL VALIDATION")
    print("=" * 60)

    X, y, _ = prepare_training_data(monthly)

    X_train = X.iloc[:-12]
    y_train = y.iloc[:-12]

    X_test = X.iloc[-12:]
    y_test = y.iloc[-12:]

    model = create_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    baseline = monthly.iloc[-24:-12].values

    mae, rmse, mape = calculate_metrics(
        y_test.values,
        predictions
    )

    baseline_mae, baseline_rmse, baseline_mape = calculate_metrics(
        y_test.values,
        baseline
    )

    print("\nRandom Forest Results:")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")

    print("\nPrevious-Year Baseline:")
    print(f"MAE:  {baseline_mae:.2f}")
    print(f"RMSE: {baseline_rmse:.2f}")
    print(f"MAPE: {baseline_mape:.2f}%")

    return {
        "one_step_mae": mae,
        "one_step_rmse": rmse,
        "one_step_mape": mape,
        "one_step_baseline_mae": baseline_mae,
        "one_step_baseline_rmse": baseline_rmse,
        "one_step_baseline_mape": baseline_mape
    }


# ==========================================
# FUTURE 12-MONTH FORECAST
# ==========================================

def generate_future_forecast(monthly, start_year):

    print("\n" + "=" * 60)
    print("FUTURE 12-MONTH FORECAST")
    print("=" * 60)

    X, y, _ = prepare_training_data(monthly)

    model = create_model()

    model.fit(X, y)

    future_dates = pd.date_range(
        start=monthly.index[-1] + pd.DateOffset(months=1),
        periods=FORECAST_MONTHS,
        freq="MS"
    )

    future_predictions = recursive_forecast(
        model,
        monthly.values,
        future_dates,
        start_year
    )

    forecast_df = pd.DataFrame({
        "month": future_dates.strftime("%Y-%m"),
        "predicted_complaints": np.round(
            future_predictions
        ).astype(int)
    })

    forecast_df.to_csv(
        FUTURE_PATH,
        index=False
    )

    print("\nFuture Predictions:")
    print(forecast_df.to_string(index=False))

    # Save final trained model.
    joblib.dump(model, MODEL_PATH)

    print("\nFinal model saved.")

    # Feature importance.
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values(
        by="importance",
        ascending=False
    )

    print("\nTop Important Features:")
    print(importance.head(10).to_string(index=False))

    # Historical and future graph.
    plt.figure(figsize=(13, 6))

    plt.plot(
        monthly.index,
        monthly.values,
        label="Historical Complaints"
    )

    plt.plot(
        future_dates,
        future_predictions,
        marker="o",
        linestyle="--",
        label="Future Forecast"
    )

    plt.title("Vehicle Complaint Forecast")
    plt.xlabel("Month")
    plt.ylabel("Number of Complaints")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(GRAPH_PATH, dpi=300)
    plt.close()

    print("\nFuture forecast graph saved.")

    return forecast_df


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("=" * 60)
    print("VEHICLE COMPLAINT PREDICTIVE ANALYSIS")
    print("=" * 60)

    monthly = load_monthly_data()

    X, y, start_year = prepare_training_data(monthly)

    print("\nSupervised observations:", len(X))
    print("Features used:", len(X.columns))

    # Original one-step validation.
    one_step_results = one_step_validation(
        monthly,
        start_year
    )

    # New recursive 12-month validation.
    recursive_results = validate_recursive_forecast(
        monthly,
        start_year
    )

    # Forecast 12 months after the dataset's final month.
    future_forecast = generate_future_forecast(
        monthly,
        start_year
    )

    # Save all model metrics.
    all_metrics = {
        **one_step_results,
        **recursive_results
    }

    metrics_df = pd.DataFrame(
        list(all_metrics.items()),
        columns=["metric", "value"]
    )

    metrics_df.to_csv(
        METRICS_PATH,
        index=False
    )

    print("\n" + "=" * 60)
    print("PREDICTIVE ANALYSIS COMPLETED")
    print("=" * 60)

    print("\nGenerated files:")
    print("1. vehicle_complaint_model.pkl")
    print("2. future_complaint_predictions.csv")
    print("3. prediction_model_metrics.csv")
    print("4. complaint_prediction_graph.png")
    print("5. recursive_validation_graph.png")

    print(
        "\nImportant: Future predictions begin after the final "
        "month available in the dataset. They are not live "
        "predictions from the current date."
    )


if __name__ == "__main__":
    main()
