import csv
import io
import tempfile
import unittest
from pathlib import Path

from src.database import (
    add_prediction,
    clear_predictions,
    export_predictions_csv,
    get_predictions,
    initialize_database,
)


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "predictions.sqlite3"
        initialize_database(self.database_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_stores_and_reads_prediction(self) -> None:
        add_prediction(self.database_path, 7, 0.91, "drawn")
        records = get_predictions(self.database_path)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["digit"], 7)
        self.assertEqual(records[0]["input_type"], "drawn")
        self.assertIn("T", records[0]["created_at"])

    def test_csv_export_contains_headers_and_saved_row(self) -> None:
        add_prediction(self.database_path, 2, 0.75, "uploaded")
        rows = list(csv.DictReader(io.StringIO(export_predictions_csv(self.database_path))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["digit"], "2")
        self.assertEqual(rows[0]["input_type"], "uploaded")

    def test_clear_history_removes_only_prediction_rows(self) -> None:
        add_prediction(self.database_path, 3, 0.8, "drawn")
        clear_predictions(self.database_path)
        self.assertEqual(get_predictions(self.database_path), [])

    def test_rejects_invalid_record(self) -> None:
        with self.assertRaises(ValueError):
            add_prediction(self.database_path, 10, 0.8, "drawn")


if __name__ == "__main__":
    unittest.main()
