# ============================================================
# CROP YIELD PREDICTION
# MODEL EVALUATION - M3
# ============================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (

    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ============================================================
# 1. FILE PATHS
# ============================================================

model_folder = os.path.join(BASE_DIR, "models")

output_folder = os.path.join(BASE_DIR, "outputs", "model_evaluation")


# ============================================================
# 2. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    output_folder,
    exist_ok=True
)


# ============================================================
# 3. CHECK TRAINING DATA
# ============================================================

split_path = os.path.join(
    model_folder,
    "train_test_data.pkl"
)


if not os.path.exists(split_path):

    print("ERROR: train_test_data.pkl not found.")

    print(
        "\nPlease run train_models_M3.py first."
    )

    exit()


# ============================================================
# 4. LOAD TRAIN-TEST DATA
# ============================================================

train_test_data = joblib.load(
    split_path
)


X_train = train_test_data["X_train"]

X_test = train_test_data["X_test"]

y_train = train_test_data["y_train"]

y_test = train_test_data["y_test"]


print("=" * 70)
print("CROP YIELD PREDICTION - MODEL EVALUATION")
print("=" * 70)


print("\nTraining Samples:")
print(len(X_train))


print("\nTesting Samples:")
print(len(X_test))


# ============================================================
# 5. LOAD FEATURE INFORMATION
# ============================================================

feature_information_path = os.path.join(
    model_folder,
    "feature_information.pkl"
)


if os.path.exists(feature_information_path):

    feature_information = joblib.load(
        feature_information_path
    )

    feature_columns = (
        feature_information["feature_columns"]
    )

    target_column = (
        feature_information["target_column"]
    )

else:

    feature_columns = X_test.columns.tolist()

    target_column = "Crop Yield"


print("\nTarget Column:")
print(target_column)


print("\nNumber of Features:")
print(len(feature_columns))


# ============================================================
# 6. MODEL FILES
# ============================================================

model_files = {

    "Linear Regression":
        "linear_regression.pkl",

    "Decision Tree":
        "decision_tree.pkl",

    "Random Forest":
        "random_forest.pkl",

    "Gradient Boosting":
        "gradient_boosting.pkl"
}


# ============================================================
# 7. EVALUATE MODELS
# ============================================================

results = []

predictions = {}


print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)


for model_name, filename in model_files.items():

    model_path = os.path.join(
        model_folder,
        filename
    )


    if not os.path.exists(model_path):

        print(
            f"\nWARNING: {filename} not found."
        )

        continue


    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = joblib.load(
        model_path
    )


    print(
        f"\nEvaluating {model_name}..."
    )


    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    y_pred = model.predict(
        X_test
    )


    predictions[
        model_name
    ] = y_pred


    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        y_pred
    )


    mse = mean_squared_error(
        y_test,
        y_pred
    )


    rmse = np.sqrt(
        mse
    )


    r2 = r2_score(
        y_test,
        y_pred
    )


    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    results.append({

        "Model": model_name,

        "MAE": mae,

        "MSE": mse,

        "RMSE": rmse,

        "R2_Score": r2

    })


    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print(
        "\nModel:",
        model_name
    )

    print(
        "MAE:",
        mae
    )

    print(
        "MSE:",
        mse
    )

    print(
        "RMSE:",
        rmse
    )

    print(
        "R² Score:",
        r2
    )


# ============================================================
# 8. CREATE MODEL COMPARISON DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# 9. SORT MODELS BY R² SCORE
# ============================================================

if not results_df.empty:

    results_df = results_df.sort_values(
        by="R2_Score",
        ascending=False
    )


# ============================================================
# 10. SAVE MODEL COMPARISON
# ============================================================

comparison_path = os.path.join(
    output_folder,
    "model_comparison.csv"
)


results_df.to_csv(
    comparison_path,
    index=False
)


print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)


print(
    results_df.to_string(
        index=False
    )
)


print(
    "\nModel comparison saved at:"
)

print(comparison_path)


# ============================================================
# 11. IDENTIFY BEST MODEL
# ============================================================

if not results_df.empty:

    best_model_name = (
        results_df.iloc[0]["Model"]
    )

    best_r2 = (
        results_df.iloc[0]["R2_Score"]
    )


    print("\n" + "=" * 70)
    print("BEST MODEL")
    print("=" * 70)

    print(
        "Best Model:",
        best_model_name
    )

    print(
        "R² Score:",
        best_r2
    )


# ============================================================
# 12. ACTUAL VS PREDICTED PLOT
# ============================================================

print("\nGenerating Actual vs Predicted plot...")


if not results_df.empty:

    best_predictions = predictions[
        best_model_name
    ]


    plt.figure(
        figsize=(8, 6)
    )


    plt.scatter(
        y_test,
        best_predictions,
        alpha=0.6
    )


    # Perfect prediction line

    minimum = min(
        y_test.min(),
        best_predictions.min()
    )


    maximum = max(
        y_test.max(),
        best_predictions.max()
    )


    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )


    plt.xlabel(
        "Actual Crop Yield"
    )


    plt.ylabel(
        "Predicted Crop Yield"
    )


    plt.title(
        f"Actual vs Predicted - {best_model_name}"
    )


    plt.tight_layout()


    actual_predicted_path = os.path.join(
        output_folder,
        "actual_vs_predicted.png"
    )


    plt.savefig(
        actual_predicted_path,
        dpi=300,
        bbox_inches="tight"
    )


    plt.close()


    print(
        "Saved:",
        actual_predicted_path
    )


# ============================================================
# 13. RESIDUAL PLOT
# ============================================================

print("\nGenerating Residual plot...")


if not results_df.empty:

    residuals = (
        y_test - best_predictions
    )


    plt.figure(
        figsize=(8, 6)
    )


    plt.scatter(
        best_predictions,
        residuals,
        alpha=0.6
    )


    # Zero residual reference line

    plt.axhline(
        y=0,
        linestyle="--"
    )


    plt.xlabel(
        "Predicted Crop Yield"
    )


    plt.ylabel(
        "Residual"
    )


    plt.title(
        f"Residual Plot - {best_model_name}"
    )


    plt.tight_layout()


    residual_path = os.path.join(
        output_folder,
        "residual_plot.png"
    )


    plt.savefig(
        residual_path,
        dpi=300,
        bbox_inches="tight"
    )


    plt.close()


    print(
        "Saved:",
        residual_path
    )


# ============================================================
# 14. FEATURE IMPORTANCE
# ============================================================
#
# Feature importance is available for:
#
# Decision Tree
# Random Forest
# Gradient Boosting
#
# Linear Regression uses coefficients instead.
#
# ============================================================

print("\nGenerating Feature Importance plot...")


importance_models = [

    "Decision Tree",
    "Random Forest",
    "Gradient Boosting"

]


# Prefer Random Forest if available

importance_model_name = None


if "Random Forest" in predictions:

    importance_model_name = "Random Forest"

elif "Gradient Boosting" in predictions:

    importance_model_name = "Gradient Boosting"

elif "Decision Tree" in predictions:

    importance_model_name = "Decision Tree"


if importance_model_name is not None:

    filename = model_files[
        importance_model_name
    ]


    model_path = os.path.join(
        model_folder,
        filename
    )


    importance_model = joblib.load(
        model_path
    )


    if hasattr(
        importance_model,
        "feature_importances_"
    ):

        importances = (
            importance_model.feature_importances_
        )


        importance_df = pd.DataFrame({

            "Feature": feature_columns,

            "Importance": importances

        })


        importance_df = (
            importance_df
            .sort_values(
                by="Importance",
                ascending=False
            )
        )


        # ----------------------------------------------------
        # Feature importance plot
        # ----------------------------------------------------

        plt.figure(
            figsize=(10, 6)
        )


        plt.bar(
            importance_df["Feature"],
            importance_df["Importance"]
        )


        plt.xlabel(
            "Features"
        )


        plt.ylabel(
            "Importance"
        )


        plt.title(
            f"Feature Importance - "
            f"{importance_model_name}"
        )


        plt.xticks(
            rotation=45,
            ha="right"
        )


        plt.tight_layout()


        feature_importance_path = os.path.join(
            output_folder,
            "feature_importance.png"
        )


        plt.savefig(
            feature_importance_path,
            dpi=300,
            bbox_inches="tight"
        )


        plt.close()


        print(
            "Saved:",
            feature_importance_path
        )


        # ----------------------------------------------------
        # Display top features
        # ----------------------------------------------------

        print("\nTop Important Features:")

        print(
            importance_df.head(10).to_string(
                index=False
            )
        )


# ============================================================
# 15. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 70)


print(
    "\nEvaluation Results:"
)

print(
    "1. model_comparison.csv"
)

print(
    "2. actual_vs_predicted.png"
)

print(
    "3. residual_plot.png"
)

print(
    "4. feature_importance.png"
)


print(
    "\nOutput Folder:"
)

print(output_folder)


print("=" * 70)