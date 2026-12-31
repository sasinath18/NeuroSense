from __future__ import annotations
import csv
import tempfile
import unittest
from pathlib import Path
from ml_model.ubfc_phys_research.audit_ubfc_phys import audit_dataset, questionnaire_is_3x2, sample_count


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)


def make_subject(root: Path, number: int, scenario: str):
    folder = root / f"s{number}"
    folder.mkdir(parents=True)
    (folder / f"info_s{number}.txt").write_text(f"scenario: {scenario}\n", encoding="utf-8")
    write_csv(folder / f"selfReportedAnx_s{number}.csv", [[1, 2], [3, 4], [5, 6]])
    for task in ("T1", "T2", "T3"):
        (folder / f"vid_s{number}_{task}.avi").write_bytes(b"synthetic-video")
        write_csv(folder / f"bvp_s{number}_{task}.csv", [[i / 64, i] for i in range(8)])
        write_csv(folder / f"eda_s{number}_{task}.csv", [[i / 4, i] for i in range(4)])


class AuditTests(unittest.TestCase):
    def test_complete_synthetic_tree_is_aggregate_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_subject(root, 1, "test")
            make_subject(root, 2, "ctrl")
            report = audit_dataset(root, 2)
            self.assertEqual(report["complete_subjects"], 2)
            self.assertEqual(report["profile"], "signals")
            self.assertEqual(report["expected_file_total"], 16)
            self.assertEqual(report["present_nonempty_file_total"], 16)
            self.assertEqual(report["valid_3x2_questionnaire_count"], 2)
            self.assertEqual(report["aggregate_protocol_scenario_counts"], {"test": 1, "ctrl": 1, "unknown": 0})
            self.assertEqual(report["signal_sample_summaries"]["bvp"]["files_with_numeric_samples"], 6)
            self.assertFalse(report["participant_level_rows_in_report"])
            self.assertNotIn("subjects", report)

    def test_missing_file_is_counted_without_participant_path_in_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_subject(root, 1, "test")
            (root / "s1" / "vid_s1_T3.avi").unlink()
            report = audit_dataset(root, 1, profile="full")
            self.assertEqual(report["complete_subjects"], 0)
            self.assertEqual(report["missing_empty_or_malformed_files_by_type"]["video"], 1)
            self.assertNotIn("s1", str(report))

    def test_missing_subject_counts_full_required_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            report = audit_dataset(Path(temp), 1)
            self.assertEqual(report["profile"], "signals")
            self.assertEqual(report["missing_empty_or_malformed_files_by_type"], {
                "video": 0, "bvp": 3, "eda": 3, "info": 1, "questionnaire": 1
            })

    def test_questionnaire_and_phase_semantics_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            report = audit_dataset(Path(temp), 1)
            self.assertIn("not continuous ground truth", report["label_semantics"]["phase_proxy_only"])
            self.assertIn("participant-level only", report["label_semantics"]["questionnaire"])

    def test_sample_count_handles_header_rows_and_single_row_vectors(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "samples.csv"
            write_csv(path, [["time", "value"], [0, 1], [0.1, 2], [0.2, 3]])
            self.assertEqual(sample_count(path), 3)
            write_csv(path, [[1, 2, 3, 4]])
            self.assertEqual(sample_count(path), 4)

    def test_questionnaire_must_be_three_rows_by_two_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "questionnaire.csv"
            write_csv(path, [[1, 2, 3], [4, 5, 6]])
            self.assertFalse(questionnaire_is_3x2(path))
            write_csv(path, [[1, 2], [3, 4], [5, 6]])
            self.assertTrue(questionnaire_is_3x2(path))

    def test_nested_archive_layout_and_subject_local_filename_aliases(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "s1_zip" / "s1"
            folder.mkdir(parents=True)
            (folder / "info_s1.txt").write_text("scenario: test\\n", encoding="utf-8")
            write_csv(folder / "selfReportedAnx_s99.csv", [[1, 2], [3, 4], [5, 6]])
            for task in ("T1", "T2", "T3"):
                (folder / f"vid_s1_{task}.avi").write_bytes(b"synthetic")
                write_csv(folder / f"bvp_s1_{task}.csv", [[i] for i in range(4)])
                write_csv(folder / f"eda_s1_{task}.csv", [[i] for i in range(2)])
            (folder / "vid_s88_T3.avi").write_bytes(b"synthetic-alias")
            (folder / "vid_s1_T3.avi").unlink()
            report = audit_dataset(root, 1, profile="full")
            self.assertEqual(report["complete_subjects"], 1)
            self.assertEqual(report["unique_filename_fallback_matches_by_type"]["video"], 1)
            self.assertEqual(report["unique_filename_fallback_matches_by_type"]["questionnaire"], 1)
            self.assertEqual(report["ambiguous_filename_fallbacks_by_type"]["video"], 0)

    def test_ambiguous_filename_fallback_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_subject(root, 1, "test")
            folder = root / "s1"
            (folder / "vid_s1_T3.avi").unlink()
            (folder / "vid_s40_T3.avi").write_bytes(b"candidate-a")
            (folder / "vid_s41_T3.avi").write_bytes(b"candidate-b")
            report = audit_dataset(root, 1, profile="full")
            self.assertEqual(report["complete_subjects"], 0)
            self.assertEqual(report["ambiguous_filename_fallbacks_by_type"]["video"], 1)

    def test_signals_profile_does_not_require_video_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_subject(root, 1, "test")
            for task in ("T1", "T2", "T3"):
                (root / "s1" / f"vid_s1_{task}.avi").unlink()
            report = audit_dataset(root, 1, profile="signals")
            self.assertEqual(report["complete_subjects"], 1)
            self.assertEqual(report["expected_file_total"], 8)
            self.assertEqual(report["present_nonempty_file_total"], 8)
            self.assertEqual(report["expected_files_by_type"]["video"], 0)
            self.assertEqual(report["missing_empty_or_malformed_files_by_type"]["video"], 0)

    def test_signals_profile_still_requires_each_bvp_and_eda_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_subject(root, 1, "test")
            (root / "s1" / "bvp_s1_T2.csv").unlink()
            report = audit_dataset(root, 1, profile="signals")
            self.assertEqual(report["complete_subjects"], 0)
            self.assertEqual(report["missing_empty_or_malformed_files_by_type"]["bvp"], 1)

    def test_invalid_profile_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                audit_dataset(Path(temp), 1, profile="unknown")

    def test_bad_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                audit_dataset(Path(temp) / "missing")


if __name__ == "__main__":
    unittest.main()
