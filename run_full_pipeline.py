from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_fft_classifier import (
    build_parser as build_fft_parser,
    compute_amplitude_spectra,
    ensure_trial_files,
    evaluate_classifier,
    load_trial_dataset,
    print_report,
)
from process_csv_trials import check_participants, check_sessions, parse_selection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full MFSSVEP pipeline: cut trials, extract FFT features, train classifier, and save a report."
    )
    parser.add_argument(
        "--mode",
        choices=["full", "small"],
        default="full",
        help="Preset run size. 'small' uses participants 1-3 and 3-fold CV for a quick check.",
    )
    parser.add_argument("--input-dir", default="data_in_csv", help="Directory containing raw session CSV files")
    parser.add_argument("--trial-dir", help="Directory for generated trial CSV files")
    parser.add_argument("--participants", help="Comma-separated participants or ranges, e.g. 1-35")
    parser.add_argument("--sessions", help="Comma-separated sessions or ranges, e.g. 1-9")
    parser.add_argument("--skip-cutting", action="store_true", help="Reuse existing trial files and skip trial cutting")
    parser.add_argument("--classifier", choices=["lda", "logreg"], default="lda", help="Classifier to train")
    parser.add_argument("--cv-splits", type=int, help="Cross-validation split count")
    parser.add_argument("--harmonics", type=int, default=3, help="Number of harmonics to include")
    parser.add_argument("--peaks-per-label", type=int, default=6, help="Detected base peaks per T label")
    parser.add_argument("--min-freq", type=float, default=6.0, help="Minimum frequency for FFT peak search")
    parser.add_argument("--max-freq", type=float, default=80.0, help="Maximum frequency for FFT peak search")
    parser.add_argument("--min-peak-separation", type=float, default=0.8, help="Minimum separation between selected peaks")
    parser.add_argument("--freq-map-json", help="Optional JSON file mapping labels to base frequencies")
    parser.add_argument("--report-json", help="Optional JSON output path for the final report")
    return parser


def resolve_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if args.mode == "small":
        participants = args.participants or "1-3"
        sessions = args.sessions or "1-9"
        trial_dir = args.trial_dir or "Data_trials_csv_eval_small"
        cv_splits = args.cv_splits or 3
        report_json = args.report_json or "reports/fft_small_report.json"
    else:
        participants = args.participants or "1-35"
        sessions = args.sessions or "1-9"
        trial_dir = args.trial_dir or "Data_trials_csv_eval_full"
        cv_splits = args.cv_splits or 5
        report_json = args.report_json or "reports/fft_full_report.json"

    args.participants = participants
    args.sessions = sessions
    args.trial_dir = trial_dir
    args.cv_splits = cv_splits
    args.report_json = report_json
    return args


def main() -> None:
    parser = build_parser()
    args = resolve_defaults(parser.parse_args())

    participants = parse_selection(args.participants)
    sessions = parse_selection(args.sessions)
    check_participants(participants)
    check_sessions(sessions)

    input_dir = Path(args.input_dir)
    trial_dir = Path(args.trial_dir)

    print("Step 1/3: cutting trials" if not args.skip_cutting else "Step 1/3: reusing existing trials")
    ensure_trial_files(input_dir, trial_dir, participants, sessions, args.skip_cutting)

    print("Step 2/3: loading trials and computing FFT spectra")
    eeg_trials, labels, groups, files = load_trial_dataset(trial_dir)
    spectra, freqs = compute_amplitude_spectra(eeg_trials)

    print("Step 3/3: training classifier and evaluating accuracy")
    report = evaluate_classifier(spectra, labels, groups, freqs, args)
    report["participants"] = args.participants
    report["sessions"] = args.sessions
    report["trial_dir"] = str(trial_dir)
    report["input_dir"] = str(input_dir)
    report["trial_file_count"] = len(files)

    print_report(report)

    report_path = Path(args.report_json)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()