
import csv
import io
import json
import os
import sqlite3
import pandas as pd
from datetime import datetime, timezone
import threading
import subprocess
import shutil
import tempfile
import sys
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from predictor import predict_transaction

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

DB_PATH = os.path.join(os.path.dirname(__file__), "prediction_history.db")
TRANSACTIONS_CSV = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "processed",
        "fraud_transactions_recovered.csv"
    )
)
REQUIRED_FIELDS = [
    "Transaction Amount",
    "Transaction Hour",
    "Transaction Date",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Shipping Address",
    "Billing Address",
    "Payment Method",
    "Product Category",
    "Device Used",
]

NUMERIC_FIELDS = [
    "Transaction Amount",
    "Transaction Hour",
    "Quantity",
    "Customer Age",
    "Account Age Days",
]

# --------------------------------------------------
# MODEL TRAINING CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_SCRIPTS = [
    {
        "name": "Preparing Hybrid Data",
        "path": PROJECT_ROOT / "src" / "models" / "prepare_hybrid_data.py",
        "progress": 15
    },
    {
        "name": "Training ANN",
        "path": PROJECT_ROOT / "src" / "models" / "train_ann.py",
        "progress": 40
    },
    {
        "name": "Training Extended DNN",
        "path": PROJECT_ROOT / "src" / "models" / "train_extended_dnn.py",
        "progress": 65
    },
   
]
EVALUATION_SCRIPT = (
    PROJECT_ROOT
    / "src"
    / "models"
    / "evaluate_extended_hybrid.py"
)

ARTIFACT_FILES = [
    "standalone_ann.keras",
    "ann_preprocessor.joblib",
    "extended_dnn.keras",
    "extended_dnn_data.npz",
    "hybrid_data.npz",
    "hybrid_preprocessing.joblib",
    "extended_dnn_preprocessing.joblib"
]

REPORT_FILES = [
    "optimized_extended_hybrid_metrics.json",
    "optimized_extended_hybrid_roc_curve.csv"
]



training_lock = threading.Lock()

training_state = {
    "status": "idle",
    "stage": "Not started",
    "progress": 0,
    "message": "Model training has not started.",
    "logs": [],
    "started_at": None,
    "completed_at": None,
    "error": None
}
current_training_run_id = None



@app.route("/api/transactions", methods=["GET"])
def get_transactions():
    try:
        page = max(request.args.get("page", 1, type=int), 1)
        limit = min(max(request.args.get("limit", 50, type=int), 1), 100)

        skip = (page - 1) * limit
        transactions = []

        with open(TRANSACTIONS_CSV, "r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)

            for index, row in enumerate(reader):
                if index >= skip and index < skip + limit:
                    transactions.append(row)

                if index >= skip + limit:
                    break

        total = 1472952

        return jsonify({
            "status": "success",
            "total": total,
            "page": page,
            "limit": limit,
            "total_pages": (total + limit - 1) // limit,
            "transactions": transactions
        })

    except Exception:
        app.logger.exception("Transactions fetch failed")
        return jsonify({"error": "Unable to fetch transactions"}), 500
    
# --------------------------------------------------
# BACKUP EXISTING MODEL ARTIFACTS
# --------------------------------------------------

def backup_training_files(backup_dir):
    artifacts_dir = PROJECT_ROOT / "artifacts"
    reports_dir = PROJECT_ROOT / "reports"

    backup_map = {}

    for filename in ARTIFACT_FILES:
        source = artifacts_dir / filename

        if source.exists():
            destination = backup_dir / "artifacts" / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            backup_map[source] = destination

    for filename in REPORT_FILES:
        source = reports_dir / filename

        if source.exists():
            destination = backup_dir / "reports" / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            backup_map[source] = destination

    return backup_map


def restore_training_files(backup_map):
    protected_files = [
        PROJECT_ROOT / "artifacts" / filename
        for filename in ARTIFACT_FILES
    ] + [
        PROJECT_ROOT / "reports" / filename
        for filename in REPORT_FILES
    ]

    # Restore previous files or remove newly created files
    # if the training process failed.
    for original_path in protected_files:
        if original_path in backup_map:
            original_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup_map[original_path], original_path)
        elif original_path.exists():
            original_path.unlink()


# --------------------------------------------------
# TRAINING STATUS UPDATE
# --------------------------------------------------


def update_training_state(**updates):
    with training_lock:
        training_state.update(updates)

        if current_training_run_id is not None:
            now = datetime.now(timezone.utc).isoformat()

            with sqlite3.connect(DB_PATH) as connection:
                connection.execute(
                    """
                    UPDATE training_runs
                    SET started_at = ?,
                        completed_at = ?,
                        status = ?,
                        stage = ?,
                        progress = ?,
                        message = ?,
                        logs = ?,
                        error = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        training_state["started_at"],
                        training_state["completed_at"],
                        training_state["status"],
                        training_state["stage"],
                        training_state["progress"],
                        training_state["message"],
                        json.dumps(training_state["logs"]),
                        training_state["error"],
                        now,
                        current_training_run_id
                    )
                )



# --------------------------------------------------
# BACKGROUND TRAINING WORKER
# --------------------------------------------------

def run_training_pipeline():
    backup_dir = Path(
        tempfile.mkdtemp(prefix="fraud_training_backup_")
    )

    try:
        update_training_state(
            status="running",
            stage="Preparing backup",
            progress=5,
            message="Protecting existing model artifacts.",
            logs=[],
            started_at=datetime.now(timezone.utc).isoformat(),
            completed_at=None,
            error=None
        )

        backup_map = backup_training_files(backup_dir)
        app.logger.info("Training Python executable: %s", sys.executable)
        for step in MODEL_SCRIPTS:
            script_path = step["path"]

            if not script_path.exists():
                raise FileNotFoundError(
                    f"Training script not found: {script_path}"
                )

            update_training_state(
                stage=step["name"],
                progress=step["progress"],
                message=f"{step['name']} in progress."
            )

            process = subprocess.Popen(
    [str(Path(sys.executable).resolve()), "-u", str(script_path)],
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1
            )

            for line in process.stdout:
                clean_line = line.strip()

                
            if clean_line:
                with training_lock:
                   training_state["logs"].append(clean_line)
                training_state["logs"] = training_state["logs"][-40:]

        if current_training_run_id is not None:
            with sqlite3.connect(DB_PATH) as connection:
                connection.execute(
                    """
                    UPDATE training_runs
                    SET logs = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        json.dumps(training_state["logs"]),
                        datetime.now(timezone.utc).isoformat(),
                        current_training_run_id
                    )
                )


            return_code = process.wait()

            if return_code != 0:
                raise RuntimeError(
                    f"{step['name']} failed with exit code "
                    f"{return_code}."
                )

        update_training_state(
    status="trained",
    stage="Training Completed",
    progress=90,
    message="ANN and DNN training completed successfully. Ready for model evaluation.",
    completed_at=datetime.now(timezone.utc).isoformat(),
    error=None
)
       

    except Exception as error:
        app.logger.exception("Model training pipeline failed")

        try:
            if "backup_map" in locals():
                restore_training_files(backup_map)
        except Exception:
            app.logger.exception("Artifact restoration failed")

        update_training_state(
            status="failed",
            stage="Failed",
            message="Training pipeline failed. Previous artifacts were restored where possible.",
            error=str(error),
            completed_at=datetime.now(timezone.utc).isoformat()
        )

    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)

def run_model_evaluation():
    try:
        update_training_state(
            status="evaluating",
            stage="Evaluating Hybrid Model",
            progress=95,
            message="Running actual hybrid model evaluation."
        )

        process = subprocess.Popen(
            [
                str(Path(sys.executable).resolve()),
                "-u",
                str(EVALUATION_SCRIPT)
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1
        )

        
        for line in process.stdout:
           clean_line = line.strip()

        if clean_line:
            with training_lock:
               training_state["logs"].append(clean_line)
            training_state["logs"] = training_state["logs"][-40:]

            if current_training_run_id is not None:
                with sqlite3.connect(DB_PATH) as connection:
                    connection.execute(
                        """
                        UPDATE training_runs
                        SET logs = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            json.dumps(training_state["logs"]),
                            datetime.now(timezone.utc).isoformat(),
                            current_training_run_id
                        )
                    )


        return_code = process.wait()

        if return_code != 0:
            raise RuntimeError(
                f"Model evaluation failed with exit code {return_code}."
            )

        report_path = (
            PROJECT_ROOT
            / "reports"
            / "optimized_extended_hybrid_metrics.json"
        )

        if not report_path.exists():
            raise FileNotFoundError("Evaluation report was not generated.")

        
        with open(report_path, "r", encoding="utf-8") as file:
            evaluation_results = json.load(file)

        if current_training_run_id is not None:
            with sqlite3.connect(DB_PATH) as connection:
              connection.execute(
            """
            UPDATE training_runs
            SET results = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                json.dumps(evaluation_results),
                datetime.now(timezone.utc).isoformat(),
                current_training_run_id
            )
        )

        # Prepare final model training and evaluation summary
        summary_logs = [
            "========================================",
            "FINAL MODEL TRAINING & EVALUATION SUMMARY",
            "========================================",
            "",
            "ANN Model: Training Completed",
            "DNN Model: Training Completed",
            "Hybrid Model: Evaluation Completed",
            "",
            "OPTIMIZED HYBRID MODEL CONFIGURATION",
            f"ANN Weight: {evaluation_results['ann_weight']:.2f}",
            f"DNN Weight: {evaluation_results['dnn_weight']:.2f}",
            f"Optimal Threshold: {evaluation_results['threshold']:.5f}",
            "",
            "FINAL TEST RESULTS",
            f"Accuracy: {evaluation_results['accuracy']:.2%}",
            f"Precision: {evaluation_results['precision']:.2%}",
            f"Recall: {evaluation_results['recall']:.2%}",
            f"F1-Score: {evaluation_results['f1_score']:.2%}",
            f"ROC-AUC: {evaluation_results['roc_auc']:.2%}",
            f"PR-AUC: {evaluation_results['pr_auc']:.2%}",
            "",
            f"Validation F1: {evaluation_results['validation_f1']:.2%}",
            f"Validation PR-AUC: {evaluation_results['validation_pr_auc']:.2%}",
            "",
            f"Confusion Matrix: {evaluation_results['confusion_matrix']}",
            "========================================",
            "MODEL EVALUATION FINISHED SUCCESSFULLY",
            "========================================"
        ]

        update_training_state(
            status="completed",
            stage="Evaluation Completed",
            progress=100,
            message="Model training and evaluation completed successfully.",
            completed_at=datetime.now(timezone.utc).isoformat(),
            logs=summary_logs,
            results=evaluation_results,
            error=None
        )

    except Exception as error:
        app.logger.exception("Model evaluation failed")

        update_training_state(
            status="evaluation_failed",
            stage="Evaluation Failed",
            message="Model evaluation failed.",
            error=str(error),
            completed_at=datetime.now(timezone.utc).isoformat()
        )
    

def init_database():
    with sqlite3.connect(DB_PATH) as connection:
        # Existing prediction history
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                payload TEXT NOT NULL,
                result TEXT NOT NULL,
                source TEXT NOT NULL
            )
        """)

        # Persistent ML training and evaluation history
        connection.execute("""
            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT,
                completed_at TEXT,
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                progress INTEGER DEFAULT 0,
                message TEXT,
                logs TEXT DEFAULT '[]',
                error TEXT,
                updated_at TEXT NOT NULL
            )
        """)
            
        columns = [
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(training_runs)"
            ).fetchall()
        ]

        if "results" not in columns:
            connection.execute(
                "ALTER TABLE training_runs ADD COLUMN results TEXT"
            )


def save_history(payload, result, source="single"):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """
            INSERT INTO prediction_history
            (created_at, payload, result, source)
            VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                json.dumps(payload),
                json.dumps(result),
                source,
            ),
        )
def restore_latest_training_state():
    global current_training_run_id

    with sqlite3.connect(DB_PATH) as connection:
        row = connection.execute(
            """
            SELECT id, started_at, completed_at, status, stage,
                   progress, message, logs, error, results
            FROM training_runs
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

        if row is None:
            return

        (
            run_id,
            started_at,
            completed_at,
            status,
            stage,
            progress,
            message,
            logs,
            error,
            results
        ) = row

        # A process restart cannot resume an interrupted operation.
        if status in ("running", "evaluating"):
            status = "interrupted"
            stage = "Interrupted"
            message = "Backend restarted before this run finished."
            error = "Training or evaluation was interrupted by a backend restart."
            completed_at = datetime.now(timezone.utc).isoformat()

            connection.execute(
                """
                UPDATE training_runs
                SET status = ?, stage = ?, message = ?,
                    error = ?, completed_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    stage,
                    message,
                    error,
                    completed_at,
                    datetime.now(timezone.utc).isoformat(),
                    run_id
                )
            )

    current_training_run_id = run_id

    with training_lock:
        training_state.update({
            "status": status,
            "stage": stage,
            "progress": progress,
            "message": message,
            "logs": json.loads(logs or "[]"),
            "started_at": started_at,
            "completed_at": completed_at,
            "error": error,
            "results": json.loads(results) if results else None
        })

init_database()
restore_latest_training_state()


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "E-Commerce Fraud Detection API is running!",
        "status": "success"
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "backend": "Flask",
        "project": "E-Commerce Transaction Fraud Detection"
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return jsonify({
                "error": "Request must contain valid JSON data"
            }), 400

        result = predict_transaction(payload)
        save_history(payload, result, "single")

        return jsonify({
            "status": "success",
            "result": result
        }), 200

    except ValueError as error:
        return jsonify({
            "status": "error",
            "error": str(error)
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "status": "error",
            "error": "Internal prediction error"
        }), 500

MAX_BULK_ROWS = 10_000
@app.route("/api/predict/bulk", methods=["POST"])
def bulk_predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "Please upload a CSV file"}), 400

        file = request.files["file"]

        if not file.filename.lower().endswith(".csv"):
            return jsonify({"error": "Only CSV files are supported"}), 400

        content = file.read().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(content))

        if not reader.fieldnames:
            return jsonify({"error": "CSV file is empty"}), 400

        missing = [
            field for field in REQUIRED_FIELDS
            if field not in reader.fieldnames
        ]


        rows = list(reader)
        if len(rows) > MAX_BULK_ROWS:
            return {
        "error": (
            f"Maximum {MAX_BULK_ROWS:,} transactions allowed per upload. "
            f"Your file contains {len(rows):,} rows."
        )
    }, 400

        if not rows:
            return jsonify({
                "error": "CSV contains no transaction records"
            }), 400

        results = []
        successful = 0
        failed = 0

        for row_number, row in enumerate(rows, start=2):
            try:
                payload = {
                    field: row.get(field, "").strip()
                    for field in REQUIRED_FIELDS
                }
                                # Validate Transaction Date
                transaction_date = payload["Transaction Date"]

                valid_formats = ["%d-%m-%Y", "%Y-%m-%d"]

                date_is_valid = False

                for date_format in valid_formats:
                    try:
                        datetime.strptime(transaction_date, date_format)
                        date_is_valid = True
                        break
                    except ValueError:
                        continue

                if not date_is_valid:
                    raise ValueError(
                        "Transaction Date must be in DD-MM-YYYY or YYYY-MM-DD format."
                    )

                # Validate numeric fields
                for field in NUMERIC_FIELDS:
                    value = payload[field]

                    if not value:
                        raise ValueError(f"{field} is required.")

                    try:
                        numeric_value = float(value)
                    except (ValueError, TypeError):
                        raise ValueError(
                            f"{field} must contain a valid number."
                        )

                    if field == "Transaction Amount" and numeric_value < 0:
                        raise ValueError(
                            "Transaction Amount cannot be negative."
                        )

                    if field == "Transaction Hour" and not 0 <= numeric_value <= 23:
                        raise ValueError(
                            "Transaction Hour must be between 0 and 23."
                        )

                    if field == "Quantity" and numeric_value < 1:
                        raise ValueError(
                            "Quantity must be at least 1."
                        )

                    if field == "Customer Age" and numeric_value < 1:
                        raise ValueError(
                            "Customer Age must be at least 1."
                        )

                    if field == "Account Age Days" and numeric_value < 0:
                        raise ValueError(
                            "Account Age Days cannot be negative."
                        )

                    payload[field] = numeric_value

                result = predict_transaction(payload)
                save_history(payload, result, "bulk")

                results.append({
                    "row": row_number,
                    "status": "success",
                    "result": result
                })
                successful += 1

            except Exception as error:
                results.append({
                    "row": row_number,
                    "status": "error",
                    "error": str(error)
                })
                failed += 1

        return jsonify({
            "status": "success",
            "total": successful + failed,
            "successful": successful,
            "failed": failed,
            "results": results
        }), 200
    except UnicodeDecodeError:
        return jsonify({"error": "CSV must use UTF-8 encoding"}), 400

    except Exception:
        app.logger.exception("Bulk prediction failed")
        return jsonify({
            "status": "error",
            "error": "Bulk prediction failed"
        }), 500


@app.route("/api/history", methods=["GET"])
def prediction_history():
    try:
        with sqlite3.connect(DB_PATH) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute("""
                SELECT id, created_at, payload, result, source
                FROM prediction_history
                ORDER BY id ASC
                LIMIT 100
            """).fetchall()

        history = [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "payload": json.loads(row["payload"]),
                "result": json.loads(row["result"]),
                "source": row["source"],
            }
            for row in rows
        ]

        return jsonify({
            "status": "success",
            "total": len(history),
            "history": history
        }), 200

    except Exception:
        app.logger.exception("History retrieval failed")
        return jsonify({
            "status": "error",
            "error": "Could not retrieve prediction history"
        }), 500


# --------------------------------------------------
# START MODEL TRAINING API
# --------------------------------------------------


@app.route("/api/training/start", methods=["POST"])
def start_model_training():
    global current_training_run_id

    with training_lock:
        if training_state["status"] in ["running", "evaluating"]:
            return jsonify({
                "status": training_state["status"],
                "message": "A training or evaluation process is already in progress."
            }), 409

        now = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(DB_PATH) as connection:
            cursor = connection.execute(
                """
                INSERT INTO training_runs
                (started_at, status, stage, progress, message, logs, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    "running",
                    "Starting",
                    2,
                    "Starting model training pipeline.",
                    json.dumps([]),
                    now
                )
            )

            current_training_run_id = cursor.lastrowid

        training_state.update({
            "status": "running",
            "stage": "Starting",
            "progress": 2,
            "message": "Starting model training pipeline.",
            "logs": [],
            "started_at": now,
            "completed_at": None,
            "error": None
        })

    thread = threading.Thread(
        target=run_training_pipeline,
        daemon=True
    )
    thread.start()

    return jsonify({
        "status": "started",
        "run_id": current_training_run_id,
        "message": "Model training started successfully."
    }), 202



# --------------------------------------------------
# TRAINING STATUS API
# --------------------------------------------------

@app.route("/api/training/status", methods=["GET"])
def get_training_status():
    with training_lock:
        current_state = dict(training_state)
        current_state["logs"] = list(training_state["logs"])

    return jsonify(current_state), 200
@app.route("/api/training/history", methods=["GET"])
def get_training_history():
    try:
        with sqlite3.connect(DB_PATH) as connection:
            connection.row_factory = sqlite3.Row

            rows = connection.execute(
                """
                SELECT
                    id,
                    started_at,
                    completed_at,
                    status,
                    stage,
                    progress,
                    message,
                    results,
                    error
                FROM training_runs
                ORDER BY id ASC
                """
            ).fetchall()

        history = []

        for row in rows:
            history.append({
                "run_id": row["id"],
                "started_at": row["started_at"],
                "completed_at": row["completed_at"],
                "status": row["status"],
                "stage": row["stage"],
                "progress": row["progress"],
                "message": row["message"],
                "results": json.loads(row["results"]) if row["results"] else None,
                "error": row["error"]
            })

        return jsonify({
            "status": "success",
            "total_runs": len(history),
            "history": history
        }), 200

    except Exception as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500

@app.route("/api/training/evaluate", methods=["POST"])
def start_model_evaluation():
    with training_lock:
        if training_state["status"] != "trained":
            return jsonify({
                "status": training_state["status"],
                "message": "Complete model training before evaluation."
            }), 409

        training_state["status"] = "evaluating"

    thread = threading.Thread(
        target=run_model_evaluation,
        daemon=True
    )
    thread.start()

    return jsonify({
        "status": "started",
        "message": "Model evaluation started successfully."
    }), 202
# --------------------------------------------------
# MODEL EVALUATION REPORT API
# --------------------------------------------------

@app.route("/api/training/evaluate", methods=["GET"])
def get_model_evaluation():
    with training_lock:
        if training_state["status"] != "completed":
            return jsonify({
            "status": training_state["status"],
            "message": "Please complete model evaluation first."
        }), 409

    report_path = (
        PROJECT_ROOT
        / "reports"
        / "optimized_extended_hybrid_metrics.json"
    )

    if not report_path.exists():
        return jsonify({
            "status": "error",
            "message": "Evaluation report not found. Run model training first."
        }), 404

    try:
        with open(report_path, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        return jsonify({
            "status": "success",
            "metrics": metrics
        }), 200

    except (OSError, json.JSONDecodeError):
        app.logger.exception("Evaluation report loading failed")
        return jsonify({
            "status": "error",
            "message": "Unable to read the evaluation report."
        }), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)