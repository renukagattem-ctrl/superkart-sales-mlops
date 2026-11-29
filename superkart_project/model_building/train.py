import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

MODEL_OUTPUT_PATH = "superkart_project/deployment/superkart_sales_model.joblib"


def train_and_track():
    # Load splits produced by data-prep job
    X_train = pd.read_csv("Xtrain.csv")
    X_test = pd.read_csv("Xtest.csv")
    y_train = pd.read_csv("ytrain.csv").values.ravel()
    y_test = pd.read_csv("ytest.csv").values.ravel()

    # Identify numerical and categorical features
    categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X_train.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    # Define XGBoost Regressor pipeline
    xgb_reg = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", xgb_reg),
        ]
    )

    # Hyperparameter grid for tuning
    param_grid = {
        "regressor__n_estimators": [100, 200],
        "regressor__max_depth": [3, 5, 7],
        "regressor__learning_rate": [0.05, 0.1],
        "regressor__subsample": [0.8, 1.0],
    }

    # Connect to MLflow tracking server if running, otherwise fallback to local mlruns
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("SuperKart_Sales_Forecasting")
    except Exception:
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("SuperKart_Sales_Forecasting")

    with mlflow.start_run(run_name="XGBoost_GridSearch_Tuning"):
        print("Starting GridSearchCV hyperparameter tuning...")
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=3,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            verbose=1,
        )
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_

        # Log best hyperparameters
        mlflow.log_params(best_params)

        # Evaluate on both train and test sets
        y_train_pred = best_model.predict(X_train)
        y_test_pred = best_model.predict(X_test)

        train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
        test_mae = float(mean_absolute_error(y_test, y_test_pred))
        test_r2 = float(r2_score(y_test, y_test_pred))

        # Log evaluation metrics
        mlflow.log_metric("train_rmse", train_rmse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_mae", test_mae)
        mlflow.log_metric("test_r2", test_r2)

        mlflow.sklearn.log_model(best_model, artifact_path="xgboost_sales_pipeline")

        print("\n=== Best Model Evaluation ===")
        print(f"Best Params : {best_params}")
        print(f"Train RMSE  : {train_rmse:.2f}")
        print(f"Test RMSE   : {test_rmse:.2f}")
        print(f"Test MAE    : {test_mae:.2f}")
        print(f"Test R2     : {test_r2:.4f}")

        # Save best model to deployment folder for Git commit
        os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
        joblib.dump(best_model, MODEL_OUTPUT_PATH)
        print(f"\nSaved best model artifact to: {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    train_and_track()
