# ============================================================
# CROP YIELD PREDICTION SYSTEM
# Flask Application (production-ready)
# ============================================================

from __future__ import annotations

import logging
import os
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.exceptions import HTTPException

from config import get_config

# ============================================================
# 1. LOGGING
# ============================================================
# Centralized logging instead of scattered `print()` calls.
# In production, `print()` output is easy to lose (buffering,
# no timestamps/levels, no log rotation). The logging module
# gives structured, leveled, timestamped output that integrates
# with process managers (gunicorn, systemd, Docker, etc.).

logger = logging.getLogger("crop_yield_app")

# ============================================================
# 2. APPLICATION FACTORY
# ============================================================
# An application factory (instead of building `app` at import
# time with hard-coded settings) makes the app configurable and
# testable: tests can create isolated app instances with a
# TestingConfig, and WSGI servers can import a single `app`
# object built with ProductionConfig.


def create_app(config_class=None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class or get_config())

    logging.basicConfig(
        level=app.config["LOG_LEVEL"],
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not os.environ.get("FLASK_SECRET_KEY"):
        logger.warning(
            "FLASK_SECRET_KEY is not set. Using a randomly generated key for "
            "this process only - sessions and flash messages will not "
            "survive an application restart. Set FLASK_SECRET_KEY in your "
            "environment for production deployments."
        )

    _ensure_directories(app)
    _load_ml_artifacts(app)
    _register_csrf_protection(app)
    _register_routes(app)
    _register_error_handlers(app)
    _register_security_headers(app)

    return app


# ============================================================
# 2b. LIGHTWEIGHT CSRF PROTECTION
# ============================================================
# A minimal, dependency-free CSRF guard: a random per-session
# token is embedded as a hidden field in every state-changing
# form and verified on submission. This is intentionally simple
# (no new third-party dependency) but follows the same
# double-submit-token principle as Flask-WTF's CSRFProtect.


def _register_csrf_protection(app: Flask) -> None:
    def csrf_token() -> str:
        if "_csrf_token" not in session:
            session["_csrf_token"] = secrets.token_hex(32)
        return session["_csrf_token"]

    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.before_request
    def enforce_csrf():
        if request.method not in ("POST", "PUT", "PATCH", "DELETE"):
            return None
        # JSON/API clients are not form-submission targets for this app,
        # so only guard classic HTML form posts.
        submitted = request.form.get("csrf_token", "")
        expected = session.get("_csrf_token", "")
        if not submitted or not expected or not secrets.compare_digest(submitted, expected):
            logger.warning("CSRF validation failed for %s %s", request.method, request.path)
            abort(400, description="Invalid or missing CSRF token. Please refresh and try again.")
        return None


def _ensure_directories(app: Flask) -> None:
    """Create all directories the application depends on."""
    for folder in (
        app.config["DATASET_DIR"],
        app.config["MODEL_DIR"],
        app.config["OUTPUT_DIR"],
        app.config["EDA_OUTPUT_DIR"],
        app.config["MODEL_EVALUATION_DIR"],
        app.config["REPORT_DIR"],
    ):
        Path(folder).mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. MACHINE LEARNING ARTIFACT REGISTRY
# ============================================================

MODEL_KEY_MAP = {
    "linear_regression": "Linear Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}

MODEL_DESCRIPTIONS = {
    "Linear Regression": (
        "A statistical regression model that learns the relationship "
        "between input agricultural features and crop yield."
    ),
    "Decision Tree": (
        "A tree-based machine learning model that uses decision rules "
        "to estimate crop yield."
    ),
    "Random Forest": (
        "An ensemble model that combines multiple decision trees to "
        "improve prediction accuracy and stability."
    ),
    "Gradient Boosting": (
        "An ensemble learning method that builds models sequentially "
        "to reduce prediction errors."
    ),
}

# Canonical, model-verified feature order (see models/feature_information.pkl).
# Used only as a fallback if that file is unavailable at runtime.
DEFAULT_FEATURE_ORDER = [
    "Crop",
    "Crop_Year",
    "Season",
    "State",
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
]

TARGET_CANDIDATES = [
    "Yield",
    "yield",
    "Crop_Yield",
    "crop_yield",
    "Crop Yield",
    "crop yield",
    "Yield_ton_per_hectare",
    "yield_ton_per_hectare",
    "Yield_tons_per_hectare",
    "yield_tons_per_hectare",
    "Production",
    "production",
]

DATASET_ALTERNATIVES = [
    "crop_yield.csv",
    "crop_yield(1).csv",
    "crop_yield(2).csv",
    "crop_yield(3).csv",
    "crop_yield_raw.csv",
    "Crop_Yield_Prediction.Raw.csv",
    "crop yield.csv",
    "Crop Yield Prediction.csv",
]


class MLArtifacts:
    """Holds every model/preprocessing object loaded from disk at startup.

    Loading everything once at startup (instead of on every request) avoids
    repeated disk I/O and deserialization cost, which matters a lot for
    trained model files that can be several MB each.
    """

    def __init__(self, app: Flask):
        self.model_dir = Path(app.config["MODEL_DIR"])

        self.model_files = {
            "Linear Regression": self.model_dir / "linear_regression.pkl",
            "Decision Tree": self.model_dir / "decision_tree.pkl",
            "Random Forest": self.model_dir / "random_forest.pkl",
            "Gradient Boosting": self.model_dir / "gradient_boosting.pkl",
        }

        self._model_cache: dict[str, Any] = {}

        self.preprocessor_metadata = self._safe_load(
            self.model_dir / "preprocessor_metadata.pkl", "preprocessor metadata"
        )
        self.label_encoders = self._safe_load(
            self.model_dir / "label_encoders.pkl", "label encoders"
        )
        self.scaler = self._safe_load(self.model_dir / "scaler.pkl", "scaler")

        feature_info = self._safe_load(
            self.model_dir / "feature_information.pkl", "feature information"
        )
        self.feature_order = (
            feature_info.get("feature_columns", DEFAULT_FEATURE_ORDER)
            if feature_info
            else DEFAULT_FEATURE_ORDER
        )

    @staticmethod
    def _safe_load(path: Path, label: str):
        if not path.is_file():
            logger.info("%s not found at %s (optional).", label.capitalize(), path)
            return None
        try:
            return joblib.load(path)
        except Exception:
            logger.exception("Failed to load %s from %s", label, path)
            return None

    def model_status(self) -> dict[str, bool]:
        return {name: path.is_file() for name, path in self.model_files.items()}

    def trained_model_count(self) -> int:
        return sum(1 for available in self.model_status().values() if available)

    def model_information(self) -> list[dict[str, Any]]:
        status = self.model_status()
        return [
            {
                "name": name,
                "available": status[name],
                "description": MODEL_DESCRIPTIONS.get(name, ""),
            }
            for name in self.model_files
        ]

    def load_model(self, model_name: str):
        """Load (and cache) a trained model by its display name."""
        if model_name not in self.model_files:
            return None
        if model_name in self._model_cache:
            return self._model_cache[model_name]

        path = self.model_files[model_name]
        if not path.is_file():
            return None
        try:
            model = joblib.load(path)
        except Exception:
            logger.exception("Failed to load model '%s' from %s", model_name, path)
            return None

        self._model_cache[model_name] = model
        return model

    def available_categories(self) -> tuple[list[str], list[str], list[str]]:
        """Return (crops, states, seasons) for populating form dropdowns."""
        crops: list[str] = []
        states: list[str] = []
        seasons: list[str] = []

        if self.label_encoders:
            if "Crop" in self.label_encoders:
                crops = sorted(str(c).title() for c in self.label_encoders["Crop"].classes_)
            if "State" in self.label_encoders:
                states = sorted(str(s).title() for s in self.label_encoders["State"].classes_)
            if "Season" in self.label_encoders:
                seasons = sorted(
                    str(s).title() for s in self.label_encoders["Season"].classes_
                )

        return crops, states, seasons


def _load_ml_artifacts(app: Flask) -> None:
    app.extensions = getattr(app, "extensions", {})
    app.extensions["ml"] = MLArtifacts(app)


# ============================================================
# 4. DATASET LOADING (with lightweight mtime-based caching)
# ============================================================
#
# The dataset CSV can be re-read on nearly every page view
# (home, dataset, dashboard, API). Re-parsing a large CSV on
# every single request is wasteful. We cache the parsed
# DataFrame and only reload it when the underlying file's
# modification time changes.

_dataset_cache: dict[str, Any] = {"path": None, "mtime": None, "df": None}


def _find_dataset(app: Flask) -> str | None:
    dataset_dir = Path(app.config["DATASET_DIR"])

    raw_dataset = dataset_dir / "Crop_Yield_Prediction.Raw.csv"
    if raw_dataset.is_file():
        return str(raw_dataset)

    for filename in DATASET_ALTERNATIVES:
        candidate = dataset_dir / filename
        if candidate.is_file():
            return str(candidate)

    if dataset_dir.is_dir():
        try:
            csv_files = sorted(
                f.name for f in dataset_dir.iterdir()
                if f.is_file() and f.suffix.lower() == ".csv"
            )
        except OSError:
            logger.exception("Unable to list dataset directory: %s", dataset_dir)
            return None
        if csv_files:
            return str(dataset_dir / csv_files[0])

    return None


def load_dataset(app: Flask) -> tuple[pd.DataFrame | None, str | None]:
    """Load the active dataset, using an mtime-based in-memory cache."""
    dataset_path = _find_dataset(app)
    if dataset_path is None:
        return None, None

    cache_enabled = app.config.get("DATASET_CACHE_ENABLED", True)
    try:
        mtime = os.path.getmtime(dataset_path)
    except OSError:
        mtime = None

    if (
        cache_enabled
        and _dataset_cache["path"] == dataset_path
        and _dataset_cache["mtime"] == mtime
        and _dataset_cache["df"] is not None
    ):
        return _dataset_cache["df"].copy(), dataset_path

    try:
        df = pd.read_csv(dataset_path)
    except Exception:
        logger.exception("Failed to read dataset at %s", dataset_path)
        return None, dataset_path

    # Remove pandas auto-index columns and normalize header whitespace.
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]
    df.columns = [str(column).strip() for column in df.columns]

    if cache_enabled:
        _dataset_cache.update(path=dataset_path, mtime=mtime, df=df)

    return df.copy(), dataset_path


def get_target_column(df: pd.DataFrame | None) -> str | None:
    if df is None or df.empty:
        return None

    for column in TARGET_CANDIDATES:
        if column in df.columns:
            return column

    for column in df.columns:
        if "yield" in str(column).strip().lower():
            return column

    return None


def get_dataset_summary(df: pd.DataFrame | None) -> dict[str, Any]:
    empty_summary = {
        "rows": 0,
        "columns": 0,
        "missing_values": 0,
        "numeric_columns": 0,
        "categorical_columns": 0,
        "target_column": "Not identified",
        "target_mean": None,
        "target_min": None,
        "target_max": None,
    }
    if df is None:
        return empty_summary

    target_column = get_target_column(df)
    target_mean = target_min = target_max = None

    if target_column:
        target_values = pd.to_numeric(df[target_column], errors="coerce")
        if target_values.notna().any():
            target_mean = round(float(target_values.mean()), 2)
            target_min = round(float(target_values.min()), 2)
            target_max = round(float(target_values.max()), 2)

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_values": int(df.isnull().sum().sum()),
        "numeric_columns": int(len(df.select_dtypes(include=np.number).columns)),
        "categorical_columns": int(len(df.select_dtypes(exclude=np.number).columns)),
        "target_column": target_column or "Not identified",
        "target_mean": target_mean,
        "target_min": target_min,
        "target_max": target_max,
    }


def read_csv_safe(path: Path) -> pd.DataFrame | None:
    """Read a CSV file, logging and swallowing errors instead of crashing a route."""
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path).fillna("")
    except Exception:
        logger.exception("Failed to read CSV file at %s", path)
        return None


# ============================================================
# 5. PREDICTION INPUT VALIDATION / PREPROCESSING
# ============================================================

MIN_CROP_YEAR = 1900
MAX_CROP_YEAR = datetime.now().year + 1


class PredictionInputError(ValueError):
    """Raised when user-submitted prediction inputs fail validation."""


def _parse_positive_float(raw_value: str, field_label: str) -> float:
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise PredictionInputError(f"{field_label} must be a valid number.") from None
    if value < 0:
        raise PredictionInputError(f"{field_label} cannot be negative.")
    if not np.isfinite(value):
        raise PredictionInputError(f"{field_label} must be a finite number.")
    return value


def _encode_category(label_encoders, column: str, raw_value: str) -> int:
    """Encode a categorical form value using the fitted LabelEncoder.

    Training used lower-cased, stripped category strings (see
    src/final_preprocess_M2.py), so inputs are normalized the same way
    before lookup. Unknown/unrecognized values raise a clear validation
    error instead of silently defaulting to an arbitrary class, which
    would otherwise produce a misleading prediction.
    """
    value = str(raw_value).strip().lower()
    if not value:
        raise PredictionInputError(f"Please select a {column}.")

    if not label_encoders or column not in label_encoders:
        return 0

    encoder = label_encoders[column]
    if value not in encoder.classes_:
        raise PredictionInputError(
            f"'{raw_value}' is not a recognized {column.lower()}."
        )
    return int(encoder.transform([value])[0])


def preprocess_prediction_input(ml: MLArtifacts, form_data: dict[str, str]) -> pd.DataFrame:
    """Encode and scale raw form inputs exactly as done during training."""

    encoded_crop = _encode_category(ml.label_encoders, "Crop", form_data.get("crop", ""))
    encoded_state = _encode_category(ml.label_encoders, "State", form_data.get("state", ""))
    encoded_season = _encode_category(
        ml.label_encoders, "Season", form_data.get("season", "")
    )

    crop_year = _parse_positive_float(form_data.get("crop_year", ""), "Crop year")
    if not (MIN_CROP_YEAR <= crop_year <= MAX_CROP_YEAR):
        raise PredictionInputError(
            f"Crop year must be between {MIN_CROP_YEAR} and {MAX_CROP_YEAR}."
        )

    raw_numeric_values = {
        "Crop_Year": crop_year,
        "Area": _parse_positive_float(form_data.get("area", ""), "Area"),
        "Annual_Rainfall": _parse_positive_float(
            form_data.get("rainfall", ""), "Annual rainfall"
        ),
        "Fertilizer": _parse_positive_float(form_data.get("fertilizer", ""), "Fertilizer"),
        "Pesticide": _parse_positive_float(form_data.get("pesticide", ""), "Pesticide"),
    }

    scaled_numeric_values = dict(raw_numeric_values)
    if ml.preprocessor_metadata and ml.scaler is not None:
        numeric_cols = ml.preprocessor_metadata.get("numeric_cols", [])
        for col, raw_val in raw_numeric_values.items():
            if col in numeric_cols:
                idx = numeric_cols.index(col)
                mean = ml.scaler.mean_[idx]
                scale = ml.scaler.scale_[idx]
                scaled_numeric_values[col] = (raw_val - mean) / scale

    feature_values = {
        "Crop": encoded_crop,
        "Crop_Year": scaled_numeric_values["Crop_Year"],
        "Season": encoded_season,
        "State": encoded_state,
        "Area": scaled_numeric_values["Area"],
        "Annual_Rainfall": scaled_numeric_values["Annual_Rainfall"],
        "Fertilizer": scaled_numeric_values["Fertilizer"],
        "Pesticide": scaled_numeric_values["Pesticide"],
    }

    # Build the DataFrame in the exact column order the model was trained
    # on (models/feature_information.pkl), rather than a hard-coded order
    # that could silently drift out of sync with the trained models.
    ordered = {col: [feature_values[col]] for col in ml.feature_order if col in feature_values}
    return pd.DataFrame(ordered)


def inverse_transform_yield(ml: MLArtifacts, scaled_prediction: float) -> float:
    """Undo StandardScaler scaling on the model's raw output, if applicable."""
    if ml.scaler is not None and ml.preprocessor_metadata:
        numeric_cols = ml.preprocessor_metadata.get("numeric_cols", [])
        if "Yield" in numeric_cols:
            idx = numeric_cols.index("Yield")
            mean = ml.scaler.mean_[idx]
            scale = ml.scaler.scale_[idx]
            return float(scaled_prediction) * scale + mean
    return float(scaled_prediction)


# ============================================================
# 6. ROUTES
# ============================================================


def _register_routes(app: Flask) -> None:
    ml: MLArtifacts = app.extensions["ml"]

    # --------------------------------------------------------
    # Home
    # --------------------------------------------------------
    @app.route("/")
    def index():
        df, dataset_path = load_dataset(app)
        summary = get_dataset_summary(df)

        return render_template(
            "index.html",
            dataset_rows=summary["rows"],
            dataset_columns=summary["columns"],
            trained_models=ml.trained_model_count(),
            model_status=ml.model_status(),
            dataset_name=os.path.basename(dataset_path) if dataset_path else "Dataset not found",
            missing_values=summary["missing_values"],
            numeric_columns=summary["numeric_columns"],
            categorical_columns=summary["categorical_columns"],
            target_column=summary["target_column"],
            target_mean=summary["target_mean"],
            target_min=summary["target_min"],
            target_max=summary["target_max"],
            model_information=ml.model_information(),
            current_year=datetime.now().year,
        )

    # --------------------------------------------------------
    # About
    # --------------------------------------------------------
    @app.route("/about")
    def about():
        return render_template("about.html")

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------
    @app.route("/dataset")
    def dataset():
        df, dataset_path = load_dataset(app)

        if df is None:
            return render_template(
                "dataset.html",
                error="Dataset file was not found.",
                dataset=[],
                columns=[],
                column_info=[],
                rows=0,
                cols=0,
                columns_count=0,
                missing_values={},
                dataset_name="Not available",
                target_column="Not identified",
                numeric_columns=0,
                categorical_columns=0,
            )

        display_df = df.head(100).fillna("")
        summary = get_dataset_summary(df)
        column_info = [
            {"name": column, "dtype": str(df[column].dtype)} for column in df.columns
        ]

        return render_template(
            "dataset.html",
            dataset=display_df.to_dict(orient="records"),
            columns=df.columns.tolist(),
            column_info=column_info,
            rows=len(df),
            cols=len(df.columns),
            columns_count=len(df.columns),
            missing_values=df.isnull().sum().to_dict(),
            dataset_name=os.path.basename(dataset_path),
            target_column=summary["target_column"],
            numeric_columns=summary["numeric_columns"],
            categorical_columns=summary["categorical_columns"],
        )

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------
    @app.route("/preprocessing")
    def preprocessing():
        dataset_dir = Path(app.config["DATASET_DIR"])
        csv_files: list[str] = []
        if dataset_dir.is_dir():
            try:
                csv_files = sorted(
                    f.name for f in dataset_dir.iterdir()
                    if f.is_file() and f.suffix.lower() == ".csv"
                )
            except OSError:
                logger.exception("Unable to list dataset directory: %s", dataset_dir)

        return render_template("preprocessing.html", preprocessing_files=csv_files)

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------
    @app.route("/visualization")
    def visualization():
        output_dir = Path(app.config["OUTPUT_DIR"])
        images = []
        valid_extensions = (".png", ".jpg", ".jpeg", ".webp")

        if output_dir.is_dir():
            for path in output_dir.rglob("*"):
                if path.is_file() and path.suffix.lower() in valid_extensions:
                    relative_path = path.relative_to(output_dir).as_posix()
                    images.append({"name": path.name, "path": relative_path})

        return render_template("visualization.html", images=images)

    # --------------------------------------------------------
    # Static output files (plots, CSV reports, etc.)
    # --------------------------------------------------------
    @app.route("/outputs/<path:filename>")
    def output_file(filename):
        # send_from_directory safely rejects path-traversal attempts
        # (e.g. "../../app.py") via Werkzeug's internal safe_join.
        return send_from_directory(app.config["OUTPUT_DIR"], filename)

    # --------------------------------------------------------
    # Models overview
    # --------------------------------------------------------
    @app.route("/models")
    def models():
        comparison_file = Path(app.config["MODEL_EVALUATION_DIR"]) / "model_comparison.csv"
        comparison_df = read_csv_safe(comparison_file)
        comparison = comparison_df.to_dict(orient="records") if comparison_df is not None else None

        return render_template(
            "models.html",
            models=ml.model_information(),
            model_status=ml.model_status(),
            comparison=comparison,
            trained_models=ml.trained_model_count(),
        )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------
    @app.route("/prediction", methods=["GET", "POST"])
    def prediction():
        crops, states, seasons = ml.available_categories()

        if request.method == "GET":
            return render_template(
                "prediction.html",
                crops=crops,
                states=states,
                seasons=seasons,
                prediction=None,
                model_name=None,
                error=None,
                model_status=ml.model_status(),
                current_year=datetime.now().year,
            )

        prediction_result = None
        error = None
        selected_model = None

        try:
            selected_model_raw = request.form.get("model", "")
            selected_model = MODEL_KEY_MAP.get(selected_model_raw)
            if selected_model is None:
                raise PredictionInputError("Please select a valid prediction model.")

            model = ml.load_model(selected_model)
            if model is None:
                raise PredictionInputError(f"{selected_model} model is not available.")

            form_data = {
                "crop": request.form.get("crop", ""),
                "state": request.form.get("state", ""),
                "season": request.form.get("season", ""),
                "crop_year": request.form.get("crop_year", ""),
                "area": request.form.get("area", ""),
                "rainfall": request.form.get("rainfall", ""),
                "fertilizer": request.form.get("fertilizer", ""),
                "pesticide": request.form.get("pesticide", ""),
            }

            input_df = preprocess_prediction_input(ml, form_data)
            scaled_prediction = model.predict(input_df)[0]
            prediction_result = round(
                max(inverse_transform_yield(ml, scaled_prediction), 0.0), 4
            )

            flash("Prediction generated successfully.", "success")

        except PredictionInputError as validation_error:
            error = str(validation_error)
        except Exception:
            logger.exception("Unexpected error while generating a prediction")
            error = "An unexpected error occurred while generating the prediction."

        return render_template(
            "prediction.html",
            crops=crops,
            states=states,
            seasons=seasons,
            prediction=prediction_result,
            model_name=selected_model,
            error=error,
            model_status=ml.model_status(),
            current_year=datetime.now().year,
        )

    # --------------------------------------------------------
    # Dashboard
    # --------------------------------------------------------
    @app.route("/dashboard")
    def dashboard():
        df, dataset_path = load_dataset(app)
        summary = get_dataset_summary(df)

        return render_template(
            "dashboard.html",
            rows=summary["rows"],
            columns=summary["columns"],
            missing_values=summary["missing_values"],
            target_column=summary["target_column"],
            target_mean=summary["target_mean"] if summary["target_mean"] is not None else "-",
            target_min=summary["target_min"] if summary["target_min"] is not None else "-",
            target_max=summary["target_max"] if summary["target_max"] is not None else "-",
            numeric_columns=summary["numeric_columns"],
            categorical_columns=summary["categorical_columns"],
            trained_models=ml.trained_model_count(),
            model_status=ml.model_status(),
            dataset_name=os.path.basename(dataset_path) if dataset_path else "Not available",
        )

    # --------------------------------------------------------
    # Reports
    # --------------------------------------------------------
    @app.route("/reports")
    def reports():
        report_dir = Path(app.config["REPORT_DIR"])
        report_data = None
        report_filename = None

        if report_dir.is_dir():
            try:
                csv_files = sorted(
                    f.name for f in report_dir.iterdir()
                    if f.is_file() and f.suffix.lower() == ".csv"
                )
            except OSError:
                logger.exception("Unable to list report directory: %s", report_dir)
                csv_files = []

            if csv_files:
                report_filename = csv_files[0]
                report_df = read_csv_safe(report_dir / report_filename)
                if report_df is not None:
                    report_data = {
                        "columns": report_df.columns.tolist(),
                        "rows": report_df.to_dict(orient="records"),
                    }

        comparison_file = Path(app.config["MODEL_EVALUATION_DIR"]) / "model_comparison.csv"
        comparison_df = read_csv_safe(comparison_file)

        results = None
        comparison_data = None
        if comparison_df is not None:
            comparison_data = {
                "columns": comparison_df.columns.tolist(),
                "rows": comparison_df.to_dict(orient="records"),
            }
            # Normalize to the lowercase keys reports.html expects
            # (Model/MAE/MSE/RMSE/R2_Score -> model/mae/mse/rmse/r2).
            results = [
                {
                    "model": row.get("Model", ""),
                    "mae": row.get("MAE", ""),
                    "mse": row.get("MSE", ""),
                    "rmse": row.get("RMSE", ""),
                    "r2": row.get("R2_Score", ""),
                }
                for row in comparison_df.to_dict(orient="records")
            ]

        return render_template(
            "reports.html",
            report_data=report_data,
            report_filename=report_filename,
            comparison_data=comparison_data,
            results=results,
        )

    # --------------------------------------------------------
    # Contact
    # --------------------------------------------------------
    @app.route("/contact")
    def contact():
        return render_template("contact.html")

    @app.route("/contact/submit", methods=["POST"])
    def contact_submit():
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        message = request.form.get("message", "").strip()

        if not name:
            flash("Please enter your name.", "error")
            return redirect(url_for("contact"))
        if not email:
            flash("Please enter your email.", "error")
            return redirect(url_for("contact"))
        if not message:
            flash("Please enter your message.", "error")
            return redirect(url_for("contact"))

        email_pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
        if not re.match(email_pattern, email):
            flash("Please enter a valid email address.", "error")
            return redirect(url_for("contact"))

        logger.info("Contact form submission from %s <%s>", name, email)

        flash("Thank you. Your message has been received.", "success")
        return redirect(url_for("contact"))

    # --------------------------------------------------------
    # JSON API
    # --------------------------------------------------------
    @app.route("/api/dataset")
    def api_dataset():
        df, dataset_path = load_dataset(app)
        if df is None:
            return jsonify({"success": False, "message": "Dataset not found."}), 404

        summary = get_dataset_summary(df)
        return jsonify(
            {
                "success": True,
                "dataset": os.path.basename(dataset_path),
                "rows": summary["rows"],
                "columns": summary["columns"],
                "column_names": df.columns.tolist(),
                "target_column": summary["target_column"],
                "missing_values": summary["missing_values"],
                "numeric_columns": summary["numeric_columns"],
                "categorical_columns": summary["categorical_columns"],
                "target_mean": summary["target_mean"],
                "target_min": summary["target_min"],
                "target_max": summary["target_max"],
            }
        )

    @app.route("/api/models")
    def api_models():
        status = ml.model_status()
        return jsonify(
            {
                "success": True,
                "trained_models": ml.trained_model_count(),
                "total_models": len(status),
                "models": status,
            }
        )

    @app.route("/api/health")
    def api_health():
        df, dataset_path = load_dataset(app)
        return jsonify(
            {
                "success": True,
                "application": "Crop Yield Prediction System",
                "status": "running",
                "timestamp": datetime.now().isoformat(),
                "dataset_available": df is not None,
                "dataset": os.path.basename(dataset_path) if dataset_path else None,
                "trained_models": ml.trained_model_count(),
                "total_models": len(ml.model_files),
            }
        )


# ============================================================
# 7. ERROR HANDLERS
# ============================================================


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(404)
    def page_not_found(_error):
        return render_template("404.html"), 404

    @app.errorhandler(500)
    def internal_server_error(error):
        logger.exception("Internal server error: %s", error)
        return render_template("500.html"), 500

    @app.errorhandler(413)
    def payload_too_large(_error):
        return jsonify({"success": False, "message": "Request payload is too large."}), 413

    @app.errorhandler(400)
    def bad_request(error):
        flash(getattr(error, "description", "Bad request."), "error")
        return redirect(request.referrer or url_for("index"))

    @app.errorhandler(Exception)
    def handle_unexpected_exception(error):
        # Let Flask/Werkzeug handle its own well-formed HTTP exceptions
        # (404, 405, 413, etc.) with their normal status codes.
        if isinstance(error, HTTPException):
            return error
        logger.exception("Unhandled exception")
        return render_template("500.html"), 500


# ============================================================
# 8. SECURITY HEADERS
# ============================================================


def _register_security_headers(app: Flask) -> None:
    @app.after_request
    def set_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response


# ============================================================
# 9. WSGI ENTRY POINT
# ============================================================
# `app` is what a production WSGI server imports, e.g.:
#   gunicorn "app:app"

app = create_app()


# ============================================================
# 10. DEVELOPMENT SERVER
# ============================================================

if __name__ == "__main__":
    ml_artifacts: MLArtifacts = app.extensions["ml"]

    logger.info("=" * 70)
    logger.info("CROP YIELD PREDICTION SYSTEM")
    logger.info("=" * 70)
    logger.info("Application directory: %s", app.config["BASE_DIR"])
    logger.info("Dataset directory: %s", app.config["DATASET_DIR"])
    logger.info("Model directory: %s", app.config["MODEL_DIR"])
    logger.info("Output directory: %s", app.config["OUTPUT_DIR"])

    df, dataset_path = load_dataset(app)
    if df is not None:
        summary = get_dataset_summary(df)
        logger.info(
            "Dataset OK: file=%s rows=%s columns=%s target=%s missing=%s",
            os.path.basename(dataset_path),
            summary["rows"],
            summary["columns"],
            summary["target_column"],
            summary["missing_values"],
        )
    else:
        logger.warning("No dataset found in %s", app.config["DATASET_DIR"])

    for name, available in ml_artifacts.model_status().items():
        logger.info("Model '%s': %s", name, "AVAILABLE" if available else "NOT FOUND")
    logger.info("Trained models: %s", ml_artifacts.trained_model_count())

    logger.info(
        "Starting development server on http://%s:%s",
        app.config["HOST"],
        app.config["PORT"],
    )

    # NOTE: debug=True enables the interactive Werkzeug debugger, which
    # allows arbitrary code execution from the browser. It must never be
    # enabled outside local development. It is controlled here entirely
    # by FLASK_DEBUG / FLASK_ENV, never hard-coded to True.
    app.run(host=app.config["HOST"], port=app.config["PORT"], debug=app.config["DEBUG"])
