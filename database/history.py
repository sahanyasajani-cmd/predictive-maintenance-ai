
import sqlite3
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

DATABASE_FOLDER = ROOT / "database"
DATABASE_FOLDER.mkdir(exist_ok=True)

DATABASE_PATH = DATABASE_FOLDER / "prediction_history.db"

def get_connection():
    return sqlite3.connect(DATABASE_PATH)

def initialize_database():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,
            engine_id INTEGER,
            prediction_type TEXT NOT NULL,
            predicted_rul REAL,
            anomaly_percentage REAL,
            maintenance_risk TEXT,
            recommendation TEXT,
            risk_explanation TEXT,
            created_at TEXT NOT NULL,
            anomaly_result TEXT,
            anomaly_score REAL

        )
    """)

    # Add new columns to existing databases if they are missing
    cursor.execute("PRAGMA table_info(prediction_history)")
    existing_columns = [column[1] for column in cursor.fetchall()]

    if "anomaly_result" not in existing_columns:
        cursor.execute("""
            ALTER TABLE prediction_history
            ADD COLUMN anomaly_result TEXT
        """)

    if "anomaly_score" not in existing_columns:
        cursor.execute("""
            ALTER TABLE prediction_history
            ADD COLUMN anomaly_score REAL
        """)

    connection.commit()
    connection.close()

def save_prediction(
    engine_id=None,
    prediction_type="RUL",
    predicted_rul=None,
    anomaly_percentage=None,
    maintenance_risk=None,
    recommendation=None,
    risk_explanation=None,
    anomaly_result=None,
    anomaly_score=None
):

    connection = get_connection()
    cursor = connection.cursor()

    created_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    cursor.execute("""
        INSERT INTO prediction_history (

            engine_id,
            prediction_type,
            predicted_rul,
            anomaly_percentage,
            maintenance_risk,
            recommendation,
            risk_explanation,
            created_at,
            anomaly_result,
            anomaly_score

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

    """, (
        engine_id,
        prediction_type,
        predicted_rul,
        anomaly_percentage,
        maintenance_risk,
        recommendation,
        risk_explanation,
        created_at,
        anomaly_result,
        anomaly_score
    ))

    connection.commit()

    record_id = cursor.lastrowid

    connection.close()

    return record_id

def get_prediction_history(limit=100):

    connection = get_connection()
    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM prediction_history
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))

    records = [dict(row) for row in cursor.fetchall()]

    connection.close()

    return records

def get_total_predictions():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT COUNT(*)
        FROM prediction_history
    """)

    total = cursor.fetchone()[0]

    connection.close()

    return total

if __name__ == "__main__":

    initialize_database()

    print("Database initialized successfully!")
    print("Database location:", DATABASE_PATH)
    print("Total prediction records:", get_total_predictions())