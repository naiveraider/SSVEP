from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from process_csv_trials import FS, check_participants, check_sessions, cut_trials, parse_selection


TRIAL_FILENAME_RE = re.compile(r"^(P\d{2})_(T\d+)_(R\d+)_(\d+)\.csv$")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cut trials, extract FFT amplitude features, and classify trial files by T label."
    )
    parser.add_argument("--input-dir", default="data_in_csv", help="Directory containing raw session CSV files")
    parser.add_argument("--trial-dir", default="Data_trials_csv", help="Directory containing or receiving cut trial CSVs")
    parser.add_argument("--participants", default="1-35", help="Comma-separated participants or ranges, e.g. 1,3,5-8")
    parser.add_argument("--sessions", default="1-9", help="Comma-separated sessions or ranges, e.g. 1,2-5")
    parser.add_argument("--skip-cutting", action="store_true", help="Reuse existing trial files and skip calling process_csv_trials")
    parser.add_argument("--classifier", choices=["lda", "logreg"], default="lda", help="Classifier to train on FFT features")
    parser.add_argument("--cv-splits", type=int, default=5, help="Cross-validation split count")
    parser.add_argument("--harmonics", type=int, default=3, help="Number of harmonics to include for each detected target peak")
    parser.add_argument("--peaks-per-label", type=int, default=6, help="How many dominant base peaks to estimate per T label when no frequency map is provided")
    parser.add_argument("--min-freq", type=float, default=6.0, help="Minimum frequency for FFT peak search")
    parser.add_argument("--max-freq", type=float, default=80.0, help="Maximum frequency for FFT peak search")
    parser.add_argument("--min-peak-separation", type=float, default=0.8, help="Minimum separation between selected base peaks in Hz")
    parser.add_argument("--freq-map-json", help="Optional JSON file mapping labels to base frequencies, e.g. {'T1':[8,10], 'T21':[8,12]}")
    parser.add_argument("--report-json", help="Optional path to save the evaluation report as JSON")
    return parser


def ensure_trial_files(
    input_dir: Path,
    trial_dir: Path,
    participants: list[int],
    sessions: list[int],
    skip_cutting: bool,
) -> None:
    if skip_cutting:
        return
    trial_dir.mkdir(parents=True, exist_ok=True)
    for participant in participants:
        cut_trials(participant, sessions, input_dir, trial_dir)


def parse_trial_metadata(path: Path) -> dict[str, str]:
    match = TRIAL_FILENAME_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected trial file name: {path.name}")
    participant, label_t, round_label, trial_num = match.groups()
    return {
        "participant": participant,
        "label": label_t,
        "round": round_label,
        "trial_num": trial_num,
    }


def load_trial_dataset(trial_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    trial_files = sorted(trial_dir.glob("P*/*.csv"))
    if not trial_files:
        raise FileNotFoundError(f"No trial files found under {trial_dir}")

    eeg_trials: list[np.ndarray] = []
    labels: list[str] = []
    groups: list[str] = []
    kept_files: list[str] = []

    for path in trial_files:
        meta = parse_trial_metadata(path)
        trial = np.loadtxt(path, delimiter=",")
        if trial.ndim != 2:
            raise ValueError(f"Trial file is not a 2D matrix: {path}")
        if trial.shape[0] == 7:
            eeg = trial[1:7]
        elif trial.shape[0] == 6:
            eeg = trial
        else:
            raise ValueError(f"Unexpected trial row count {trial.shape[0]} in {path}")
        eeg_trials.append(eeg)
        labels.append(meta["label"])
        groups.append(meta["participant"])
        kept_files.append(str(path))

    return np.stack(eeg_trials), np.array(labels), np.array(groups), kept_files


def compute_amplitude_spectra(eeg_trials: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trial_len = eeg_trials.shape[-1]
    spectra = np.abs(np.fft.rfft(eeg_trials, axis=-1)) / trial_len
    freqs = np.fft.rfftfreq(trial_len, d=1.0 / FS)
    return spectra, freqs


def harmonic_overlap(freq_a: float, freq_b: float, tolerance_hz: float, max_harmonic: int) -> bool:
    for multiple in range(1, max_harmonic + 1):
        if abs(freq_a - multiple * freq_b) <= tolerance_hz:
            return True
        if abs(freq_b - multiple * freq_a) <= tolerance_hz:
            return True
    return False


def estimate_label_frequencies(
    spectra: np.ndarray,
    labels: np.ndarray,
    freqs: np.ndarray,
    peaks_per_label: int,
    min_freq: float,
    max_freq: float,
    min_peak_separation: float,
    harmonics: int,
) -> dict[str, list[float]]:
    band_indices = np.where((freqs >= min_freq) & (freqs <= max_freq))[0]
    if band_indices.size == 0:
        raise ValueError("No FFT bins inside the requested frequency range")

    label_freq_map: dict[str, list[float]] = {}
    unique_labels = sorted(set(labels.tolist()))

    for label in unique_labels:
        class_mask = labels == label
        class_spectrum = spectra[class_mask].mean(axis=(0, 1))
        ranked_indices = band_indices[np.argsort(class_spectrum[band_indices])[::-1]]

        selected: list[float] = []
        for spectrum_index in ranked_indices:
            candidate = float(freqs[spectrum_index])
            if any(abs(candidate - existing) < min_peak_separation for existing in selected):
                continue
            if any(harmonic_overlap(candidate, existing, min_peak_separation / 2.0, harmonics) for existing in selected):
                continue
            selected.append(candidate)
            if len(selected) >= peaks_per_label:
                break

        label_freq_map[label] = sorted(selected)

    return label_freq_map


def load_explicit_frequency_map(path: Path) -> dict[str, list[float]]:
    raw = json.loads(path.read_text())
    return {str(label): [float(value) for value in values] for label, values in raw.items()}


def build_feature_frequency_list(
    label_freq_map: dict[str, list[float]], harmonics: int, max_freq: float
) -> list[float]:
    feature_freqs: set[float] = set()
    for base_freqs in label_freq_map.values():
        for base_freq in base_freqs:
            for harmonic in range(1, harmonics + 1):
                harmonic_freq = base_freq * harmonic
                if harmonic_freq <= max_freq:
                    feature_freqs.add(round(harmonic_freq, 6))
    return sorted(feature_freqs)


def nearest_bin_indices(freqs: np.ndarray, target_freqs: list[float]) -> list[int]:
    return [int(np.argmin(np.abs(freqs - target_freq))) for target_freq in target_freqs]


def extract_feature_matrix(spectra: np.ndarray, freqs: np.ndarray, target_freqs: list[float]) -> np.ndarray:
    indices = nearest_bin_indices(freqs, target_freqs)
    selected = spectra[:, :, indices]
    return selected.reshape(selected.shape[0], -1)


def make_classifier(name: str) -> Pipeline:
    if name == "lda":
        classifier = LinearDiscriminantAnalysis()
    else:
        classifier = LogisticRegression(max_iter=5000)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ])


def choose_splitter(labels: np.ndarray, groups: np.ndarray, cv_splits: int):
    class_counts = np.unique(labels, return_counts=True)[1]
    n_splits = max(2, min(cv_splits, int(class_counts.min())))
    unique_groups = np.unique(groups)

    if unique_groups.size >= n_splits:
        try:
            return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42), n_splits, True
        except Exception:
            pass

    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42), n_splits, False


def evaluate_classifier(
    spectra: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    freqs: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, object]:
    splitter, n_splits, uses_groups = choose_splitter(labels, groups, args.cv_splits)
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)

    fold_accuracies: list[float] = []
    fold_reports: list[dict[str, object]] = []

    split_iter = splitter.split(spectra, encoded_labels, groups) if uses_groups else splitter.split(spectra, encoded_labels)

    explicit_map = load_explicit_frequency_map(Path(args.freq_map_json)) if args.freq_map_json else None

    for fold_index, (train_idx, test_idx) in enumerate(split_iter, start=1):
        train_spectra = spectra[train_idx]
        test_spectra = spectra[test_idx]
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]

        label_freq_map = explicit_map or estimate_label_frequencies(
            train_spectra,
            train_labels,
            freqs,
            args.peaks_per_label,
            args.min_freq,
            args.max_freq,
            args.min_peak_separation,
            args.harmonics,
        )
        feature_freqs = build_feature_frequency_list(label_freq_map, args.harmonics, args.max_freq)
        train_features = extract_feature_matrix(train_spectra, freqs, feature_freqs)
        test_features = extract_feature_matrix(test_spectra, freqs, feature_freqs)

        clf = make_classifier(args.classifier)
        clf.fit(train_features, train_labels)
        predictions = clf.predict(test_features)
        accuracy = accuracy_score(test_labels, predictions)
        fold_accuracies.append(float(accuracy))
        fold_reports.append(
            {
                "fold": fold_index,
                "accuracy": float(accuracy),
                "feature_frequencies_hz": feature_freqs,
                "estimated_label_frequencies_hz": label_freq_map,
                "test_size": int(len(test_idx)),
            }
        )

    return {
        "classifier": args.classifier,
        "cv_splits": n_splits,
        "used_group_split": uses_groups,
        "labels": sorted(set(labels.tolist())),
        "label_counts": {label: int(np.sum(labels == label)) for label in sorted(set(labels.tolist()))},
        "mean_accuracy": float(np.mean(fold_accuracies)),
        "std_accuracy": float(np.std(fold_accuracies)),
        "fold_accuracies": fold_accuracies,
        "fold_reports": fold_reports,
    }


def print_report(report: dict[str, object]) -> None:
    print("FFT classification report")
    print(f"  classifier: {report['classifier']}")
    print(f"  labels: {', '.join(report['labels'])}")
    print(f"  label counts: {report['label_counts']}")
    print(f"  cv_splits: {report['cv_splits']}")
    print(f"  used_group_split: {report['used_group_split']}")
    print(f"  mean_accuracy: {report['mean_accuracy']:.4f}")
    print(f"  std_accuracy: {report['std_accuracy']:.4f}")
    print("  fold_accuracies:", ", ".join(f"{value:.4f}" for value in report["fold_accuracies"]))
    if report["fold_reports"]:
        first_fold = report["fold_reports"][0]
        print(f"  first_fold_feature_frequencies_hz: {first_fold['feature_frequencies_hz']}")
        print(f"  first_fold_estimated_label_frequencies_hz: {first_fold['estimated_label_frequencies_hz']}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    participants = parse_selection(args.participants)
    sessions = parse_selection(args.sessions)
    check_participants(participants)
    check_sessions(sessions)

    input_dir = Path(args.input_dir)
    trial_dir = Path(args.trial_dir)
    ensure_trial_files(input_dir, trial_dir, participants, sessions, args.skip_cutting)

    eeg_trials, labels, groups, _ = load_trial_dataset(trial_dir)
    spectra, freqs = compute_amplitude_spectra(eeg_trials)
    report = evaluate_classifier(spectra, labels, groups, freqs, args)
    print_report(report)

    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()