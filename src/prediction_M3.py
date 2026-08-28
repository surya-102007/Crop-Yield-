# ============================================================
# CROP YIELD PREDICTION
# PREDICTION MODULE - M3
# ============================================================

import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_FOLDER = BASE_DIR


MODEL_FOLDER = os.path.join(
    PROJECT_FOLDER,
    "models"
)


OUTPUT_FOLDER = os.path.join(
    PROJECT_FOLDER,
    "outputs",
    "reports"
)


# ============================================================
# 2. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ============================================================
# 3. MODEL FILES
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
# 4. LOAD FEATURE INFORMATION
# ============================================================

feature_information_path = os.path.join(
    MODEL_FOLDER,
    "feature_information.pkl"
)


if not os.path.exists(
    feature_information_path
):

    print(
        "ERROR: feature_information.pkl not found."
    )

    print(
        "\nPlease run train_models_M3.py first."
    )

    exit()


feature_information = joblib.load(
    feature_information_path
)


feature_columns = (
    feature_information["feature_columns"]
)


target_column = (
    feature_information["target_column"]
)


# ============================================================
# 5. DISPLAY PROJECT INFORMATION
# ============================================================

print("=" * 70)

print(
    "CROP YIELD PREDICTION SYSTEM"
)

print("=" * 70)

print(
    "\nTarget Variable:",
    target_column
)

print(
    "\nNumber of Input Features:",
    len(feature_columns)
)


print("\nInput Features:")

for i, feature in enumerate(
    feature_columns,
    start=1
):

    print(
        f"{i}. {feature}"
    )


# ============================================================
# 6. LOAD TRAINING INFORMATION
# ============================================================

split_path = os.path.join(
    MODEL_FOLDER,
    "train_test_data.pkl"
)


if not os.path.exists(
    split_path
):

    print(
        "\nERROR: train_test_data.pkl not found."
    )

    print(
        "Please run train_models_M3.py first."
    )

    exit()


train_test_data = joblib.load(
    split_path
)


X_train = train_test_data["X_train"]


# ============================================================
# 7. GET USER INPUT
# ============================================================

print("\n" + "=" * 70)

print(
    "ENTER CROP INFORMATION"
)

print("=" * 70)


input_data = {}


for feature in feature_columns:

    while True:

        try:

            value = input(
                f"Enter {feature}: "
            )

            input_data[feature] = float(
                value
            )

            break

        except ValueError:

            print(
                "Please enter a valid numeric value."
            )


# ============================================================
# 8. CREATE INPUT DATAFRAME
# ============================================================

user_input = pd.DataFrame(
    [input_data]
)


# ============================================================
# 9. ENSURE FEATURE ORDER IS CORRECT
# ============================================================

user_input = user_input[
    feature_columns
]


# ============================================================
# 10. DISPLAY INPUT
# ============================================================

print("\n" + "=" * 70)

print(
    "INPUT DATA"
)

print("=" * 70)

print(
    user_input.to_string(
        index=False
    )
)


# ============================================================
# 11. LOAD MODELS AND GENERATE PREDICTIONS
# ============================================================

predictions = {}


print("\n" + "=" * 70)

print(
    "CROP YIELD PREDICTIONS"
)

print("=" * 70)


for model_name, filename in model_files.items():

    model_path = os.path.join(
        MODEL_FOLDER,
        filename
    )


    if not os.path.exists(
        model_path
    ):

        print(
            f"\nWARNING: {filename} not found."
        )

        continue


    # --------------------------------------------------------
    # Load trained model
    # --------------------------------------------------------

    model = joblib.load(
        model_path
    )


    # --------------------------------------------------------
    # Generate prediction
    # --------------------------------------------------------

    prediction = model.predict(
        user_input
    )


    predicted_yield = float(
        prediction[0]
    )


    predictions[
        model_name
    ] = predicted_yield


    # --------------------------------------------------------
    # Display prediction
    # --------------------------------------------------------

    print(
        f"\n{model_name}: "
        f"{predicted_yield:.4f}"
    )


# ============================================================
# 12. FIND FINAL PREDICTION
# ============================================================

if len(predictions) == 0:

    print(
        "\nNo trained models were found."
    )

    exit()


# ------------------------------------------------------------
# Prefer the model selected during evaluation
# ------------------------------------------------------------

best_model_file = os.path.join(
    MODEL_FOLDER,
    "best_model_name.pkl"
)


if os.path.exists(
    best_model_file
):

    best_model_name = joblib.load(
        best_model_file
    )

else:

    # If evaluation did not save a best model,
    # use Random Forest when available.

    if "Random Forest" in predictions:

        best_model_name = "Random Forest"

    elif "Gradient Boosting" in predictions:

        best_model_name = "Gradient Boosting"

    elif "Decision Tree" in predictions:

        best_model_name = "Decision Tree"

    else:

        best_model_name = list(
            predictions.keys()
        )[0]


# ============================================================
# 13. FINAL PREDICTION
# ============================================================

final_prediction = predictions[
    best_model_name
]


print("\n" + "=" * 70)

print(
    "FINAL CROP YIELD PREDICTION"
)

print("=" * 70)


print(
    "\nSelected Model:",
    best_model_name
)


print(
    "Predicted Crop Yield:",
    f"{final_prediction:.4f}"
)


# ============================================================
# 14. CREATE PREDICTION REPORT
# ============================================================

report_data = input_data.copy()


report_data[
    "Prediction_Model"
] = best_model_name


report_data[
    "Predicted_Crop_Yield"
] = final_prediction


# Add individual model predictions

for model_name, prediction_value in predictions.items():

    column_name = (
        model_name
        .replace(" ", "_")
        + "_Prediction"
    )


    report_data[
        column_name
    ] = prediction_value


report_df = pd.DataFrame(
    [report_data]
)


# ============================================================
# 15. SAVE REPORT
# ============================================================

report_path = os.path.join(
    OUTPUT_FOLDER,
    "crop_yield_report.csv"
)


# If report already exists,
# append the new prediction.

if os.path.exists(
    report_path
):

    old_report = pd.read_csv(
        report_path
    )


    final_report = pd.concat(
        [
            old_report,
            report_df
        ],
        ignore_index=True
    )

else:

    final_report = report_df


final_report.to_csv(
    report_path,
    index=False
)


# ============================================================
# 16. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)

print(
    "PREDICTION COMPLETED SUCCESSFULLY"
)

print("=" * 70)


print(
    "\nPrediction Report Saved At:"
)

print(
    report_path
)


print(
    "\nSelected Model:",
    best_model_name
)


print(
    "Predicted Crop Yield:",
    f"{final_prediction:.4f}"
)


print("\n" + "=" * 70)