"""Metadata-only local inventory audit for the UBFC-Phys research dataset."""
from __future__ import annotations
import argparse, csv, json, math, re, statistics
from pathlib import Path

TASKS = {"T1": "rest", "T2": "speech", "T3": "arithmetic"}
ASSETS = ("video", "bvp", "eda", "info", "questionnaire")
RATES = {"bvp": 64, "eda": 4}


def numeric_rows(path: Path) -> list[list[float]]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            cells = [cell.strip() for cell in row if cell.strip()]
            if not cells:
                continue
            try:
                values = [float(cell) for cell in cells]
            except ValueError:  # Ignore a header or non-numeric metadata row.
                continue
            if all(math.isfinite(value) for value in values):
                rows.append(values)
    return rows


def sample_count(path: Path) -> int:
    """Count multi-row CSV records, or numeric values in a one-row vector."""
    rows = numeric_rows(path)
    return (len(rows[0]) if len(rows) == 1 else len(rows)) if rows else 0


def questionnaire_is_3x2(path: Path) -> bool:
    """Require three numeric rows and two columns, as specified by the README."""
    rows = numeric_rows(path)
    return len(rows) == 3 and all(len(row) == 2 for row in rows)


def subject_folder(root: Path, number: int) -> Path | None:
    """Accept flat sN folders and separately extracted sN_zip/sN archives."""
    for candidate in (root / f"s{number}", root / f"s{number}_zip" / f"s{number}"):
        if candidate.is_dir():
            return candidate
    return None


def find_asset(folder: Path, expected_name: str, pattern: str) -> tuple[Path | None, bool, bool]:
    """Prefer exact names; accept only one fallback match inside this subject folder."""
    exact = folder / expected_name
    if exact.is_file() and exact.stat().st_size:
        return exact, False, False
    candidates = [path for path in folder.glob(pattern) if path.is_file() and path.stat().st_size]
    if len(candidates) == 1:
        return candidates[0], True, False
    return None, False, len(candidates) > 1


def audit_dataset(root: str | Path, expected_subjects: int = 56, profile: str = "signals") -> dict:
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root is not a directory: {root}")
    if expected_subjects < 1:
        raise ValueError("expected_subjects must be at least 1")
    if profile not in {"signals", "full"}:
        raise ValueError("profile must be 'signals' or 'full'")

    required = {"video": 3 if profile == "full" else 0, "bvp": 3, "eda": 3, "info": 1, "questionnaire": 1}
    present = dict.fromkeys(ASSETS, 0)
    missing = dict.fromkeys(ASSETS, 0)
    samples = {"bvp": [], "eda": []}
    scenarios = {"test": 0, "ctrl": 0, "unknown": 0}
    complete = discovered = valid_questionnaires = 0
    aliases = dict.fromkeys(ASSETS, 0)
    ambiguous = dict.fromkeys(ASSETS, 0)

    for number in range(1, expected_subjects + 1):
        folder = subject_folder(root, number)
        if folder is None:
            for kind, count in required.items():
                missing[kind] += count
            scenarios["unknown"] += 1
            continue
        discovered += 1
        ok = True
        info = folder / f"info_s{number}.txt"
        if info.is_file() and info.stat().st_size:
            present["info"] += 1
            metadata = info.read_text(encoding="utf-8", errors="replace").lower()
            test, ctrl = bool(re.search(r"\btest\b", metadata)), bool(re.search(r"\bctrl\b", metadata))
            scenarios["test" if test else "ctrl" if ctrl else "unknown"] += 1
        else:
            missing["info"] += 1; scenarios["unknown"] += 1; ok = False

        questionnaire, alias, is_ambiguous = find_asset(
            folder, f"selfReportedAnx_s{number}.csv", "selfReportedAnx_s*.csv"
        )
        aliases["questionnaire"] += int(alias)
        ambiguous["questionnaire"] += int(is_ambiguous)
        if questionnaire is not None:
            present["questionnaire"] += 1
            if questionnaire_is_3x2(questionnaire):
                valid_questionnaires += 1
            else:
                missing["questionnaire"] += 1; ok = False
        else:
            missing["questionnaire"] += 1; ok = False

        for task in TASKS:
            if profile == "full":
                video, alias, is_ambiguous = find_asset(
                    folder, f"vid_s{number}_{task}.avi", f"vid_s*_{task}.avi"
                )
                aliases["video"] += int(alias)
                ambiguous["video"] += int(is_ambiguous)
                if video is not None:
                    present["video"] += 1
                else:
                    missing["video"] += 1; ok = False
            for kind in ("bvp", "eda"):
                signal, alias, is_ambiguous = find_asset(
                    folder, f"{kind}_s{number}_{task}.csv", f"{kind}_s*_{task}.csv"
                )
                aliases[kind] += int(alias)
                ambiguous[kind] += int(is_ambiguous)
                count = sample_count(signal) if signal is not None else 0
                if count:
                    present[kind] += 1; samples[kind].append(count)
                else:
                    missing[kind] += 1; ok = False
        complete += int(ok)

    expected = {key: value * expected_subjects for key, value in required.items()}
    summaries = {}
    for kind, values in samples.items():
        summaries[kind] = {
            "files_with_numeric_samples": len(values),
            "min_samples": min(values) if values else None,
            "median_samples": float(statistics.median(values)) if values else None,
            "max_samples": max(values) if values else None,
            "nominal_rate_hz": RATES[kind],
            "nominal_samples_for_180s": RATES[kind] * 180,
            "note": "reference only; confirm actual CSV schema, timestamps and clip duration before alignment",
        }

    warnings = [
        "T1/rest, T2/speech and T3/arithmetic are protocol-phase proxies, not continuous self-reported stress labels.",
        "The signals profile intentionally excludes videos so wearable research can start before the larger video archive is acquired."
        if profile == "signals" else
        "The full profile requires all three task videos per participant as well as physiological signals.",
        "The pre/post CSAI questionnaire is participant-level; do not copy scores onto every signal window as instantaneous labels.",
        "The README lists video, BVP, EDA, info and questionnaire files. Do not assume raw temperature or accelerometer files are included.",
        "This checks file inventory and numeric structure only; it does not verify signal quality, video/wrist synchronization, license rights or model validity.",
        "Keep source videos, participant signals, labels and row-level outputs local. Do not commit or upload participant data to GitHub/Render.",
    ]
    if complete != expected_subjects:
        warnings.insert(0, "One or more expected subject folders are incomplete or contain missing/empty/malformed assets.")
    return {
        "dataset": "UBFC-Phys", "audit_type": "local_structural_metadata_only",
        "profile": profile,
        "expected_subjects": expected_subjects, "discovered_subject_directories": discovered,
        "complete_subjects": complete, "completeness_percent": round(100 * complete / expected_subjects, 2),
        "required_files_per_subject": required, "expected_files_by_type": expected,
        "present_nonempty_files_by_type": present, "missing_empty_or_malformed_files_by_type": missing,
        "expected_file_total": sum(expected.values()), "present_nonempty_file_total": sum(present.values()),
        "valid_3x2_questionnaire_count": valid_questionnaires, "aggregate_protocol_scenario_counts": scenarios,
        "unique_filename_fallback_matches_by_type": aliases, "ambiguous_filename_fallbacks_by_type": ambiguous,
        "task_protocol": TASKS, "signal_sample_summaries": summaries,
        "label_semantics": {
            "phase_proxy_only": "T1=rest; T2=speech; T3=arithmetic; task phase is not continuous ground truth",
            "questionnaire": "pre/post cognitive anxiety, somatic anxiety, self-confidence; participant-level only",
            "scenario": "test/ctrl is protocol metadata, not a prediction feature",
        },
        "participant_level_rows_in_report": False, "downloads_performed": False, "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Extracted folder containing s1 through s56")
    parser.add_argument("--expected-subjects", type=int, default=56)
    parser.add_argument(
        "--profile", choices=("signals", "full"), default="signals",
        help="signals: BVP/EDA/info/questionnaire only (default); full: also require all videos",
    )
    parser.add_argument("--json-out", type=Path, help="Optional aggregate report path outside the repository")
    parser.add_argument("--fail-on-incomplete", action="store_true")
    args = parser.parse_args()
    try:
        report = audit_dataset(args.dataset_root, args.expected_subjects, profile=args.profile)
    except (FileNotFoundError, ValueError, OSError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    return 2 if args.fail_on_incomplete and report["complete_subjects"] != report["expected_subjects"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
