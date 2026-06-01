from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


FS = 512
DATA_LENGTH_SECONDS = 5
TRIAL_SAMPLES = FS * DATA_LENGTH_SECONDS
TRIGGER_ROW = 7
SIGNAL_ROWS = slice(0, 7)


def check_participants(participants: list[int]) -> None:
    for participant in participants:
        if participant < 1 or participant > 35:
            raise ValueError(f"Invalid participant index: {participant}")


def check_sessions(sessions: list[int]) -> None:
    for session in sessions:
        if session < 1 or session > 9:
            raise ValueError(f"Invalid session number: {session}")


def parse_selection(spec: str) -> list[int]:
    values: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_str, end_str = part.split("-", 1)
            start = int(start_str)
            end = int(end_str)
            step = 1 if start <= end else -1
            values.extend(list(range(start, end + step, step)))
        else:
            values.append(int(part))
    if not values:
        raise ValueError("Selection cannot be empty")
    return values


def find_onsets(data: np.ndarray, trig_row: int = TRIGGER_ROW, threshold: float = 1.0) -> list[int]:
    onsets: list[int] = []
    last_call = -10**9
    for idx, value in enumerate(data[trig_row]):
        if idx - last_call < FS:
            continue
        if value >= threshold:
            onsets.append(idx)
            last_call = idx
    return onsets


def apply_trigger_fixes(participant: int, triggers_by_session: dict[int, list[int]]) -> None:
    if participant == 1 and 2 in triggers_by_session:
        triggers_by_session[2] = triggers_by_session[2][0:45]
    elif participant == 3:
        if 1 in triggers_by_session:
            triggers_by_session[1] = select_indices(triggers_by_session[1], list(range(1, 13)) + list(range(15, 27)))
        if 2 in triggers_by_session:
            triggers_by_session[2] = select_indices(triggers_by_session[2], list(range(2, 17)) + list(range(18, 33)) + list(range(35, 50)))
        if 3 in triggers_by_session:
            triggers_by_session[3] = select_indices(triggers_by_session[3], list(range(1, 16)) + list(range(17, 47)))
        if 6 in triggers_by_session:
            triggers_by_session[6] = select_indices(triggers_by_session[6], list(range(3, 23)) + list(range(25, 45)))
    elif participant == 14 and 4 in triggers_by_session:
        triggers_by_session[4] = triggers_by_session[4][3:48]
    elif participant == 22 and 7 in triggers_by_session:
        triggers_by_session[7] = select_indices(triggers_by_session[7], list(range(1, 21)) + list(range(22, 42)))
    elif participant == 31 and 5 in triggers_by_session:
        triggers_by_session[5] = triggers_by_session[5][9:54]


def select_indices(values: list[int], matlab_1based_indices: list[int]) -> list[int]:
    return [values[index - 1] for index in matlab_1based_indices]


def gen_test_sequence(participant_index: int) -> list[int]:
    seq_1f = [1, 1, 1, 1]

    seq_2f = {
        1: [21, 22, 23, 22, 23, 21, 23, 21, 22, 21, 22, 23],
        2: [23, 21, 22, 22, 23, 21, 21, 23, 22, 22, 21, 23],
        3: [23, 22, 21, 21, 23, 22, 23, 22, 21, 22, 21, 23],
        4: [22, 21, 23, 21, 23, 22, 23, 22, 21, 22, 21, 23],
        5: [23, 22, 21, 21, 23, 22, 22, 23, 21, 21, 22, 23],
        6: [23, 21, 22, 22, 23, 21, 23, 21, 22, 21, 22, 23],
        7: [23, 21, 22, 21, 22, 23, 22, 23, 21, 23, 21, 22],
        8: [22, 23, 21, 21, 22, 23, 23, 22, 21, 21, 23, 22],
        9: [22, 21, 23, 23, 22, 21, 22, 21, 23, 21, 23, 22],
    }

    seq_3f = {
        1: [31, 32, 32, 31, 32, 31, 31, 32],
        2: [32, 31, 31, 32, 31, 32, 32, 31],
    }

    idx_2f = participant_index % 9 or 9
    idx_3f = participant_index % 2 or 2
    return seq_1f + seq_2f[idx_2f] + seq_3f[idx_3f]


def expected_trigger_count(session: int) -> int:
    if session == 1:
        return 24
    if session in {2, 3, 4, 5}:
        return 45
    return 40


def save_trial_csv(output_path: Path, trial_data: np.ndarray) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_path, trial_data, delimiter=",", fmt="%.12g")


def process_participant_session(
    participant: int,
    session: int,
    data: np.ndarray,
    test_sequence: list[int],
    output_dir: Path,
) -> int:
    triggers = find_onsets(data)
    return len(triggers)


def cut_trials(participant: int, sessions: list[int], input_dir: Path, output_dir: Path) -> None:
    participant_label = f"P{participant:02d}"
    test_sequence = gen_test_sequence(participant)

    data_by_session: dict[int, np.ndarray] = {}
    triggers_by_session: dict[int, list[int]] = {}

    for session in sessions:
        csv_path = input_dir / f"{participant_label}_Ses{session}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing input file: {csv_path}")
        data = np.loadtxt(csv_path, delimiter=",")
        data_by_session[session] = data
        triggers_by_session[session] = find_onsets(data)

    apply_trigger_fixes(participant, triggers_by_session)

    for session in sessions:
        trigger_count = len(triggers_by_session[session])
        expected = expected_trigger_count(session)
        if trigger_count != expected:
            print(f"Warning: participant {participant_label} session {session} has {trigger_count} triggers, expected {expected}")

        data = data_by_session[session]
        participant_out_dir = output_dir / participant_label

        if session == 1:
            for test_idx in range(1, 5):
                for trial in range(1, 7):
                    trig_index = 6 * (test_idx - 1) + trial - 1
                    onset = triggers_by_session[session][trig_index]
                    trial_num = int(data[TRIGGER_ROW, onset])
                    name = f"{participant_label}_T1_R{test_idx}_{trial_num}"
                    trial_data = data[SIGNAL_ROWS, onset:onset + TRIAL_SAMPLES]
                    save_trial_csv(participant_out_dir / f"{name}.csv", trial_data)
        elif session in {2, 3, 4, 5}:
            for test_idx in range(1, 4):
                for trial in range(1, 16):
                    trig_index = 15 * (test_idx - 1) + trial - 1
                    onset = triggers_by_session[session][trig_index]
                    trial_num = int(data[TRIGGER_ROW, onset])
                    test_num = test_sequence[4 + 3 * (session - 2) + test_idx - 1]
                    name = f"{participant_label}_T{test_num}_R{session - 1}_{trial_num}"
                    trial_data = data[SIGNAL_ROWS, onset:onset + TRIAL_SAMPLES]
                    save_trial_csv(participant_out_dir / f"{name}.csv", trial_data)
        else:
            for test_idx in range(1, 3):
                for trial in range(1, 21):
                    trig_index = 20 * (test_idx - 1) + trial - 1
                    onset = triggers_by_session[session][trig_index]
                    trial_num = int(data[TRIGGER_ROW, onset])
                    test_num = test_sequence[16 + 2 * (session - 6) + test_idx - 1]
                    name = f"{participant_label}_T{test_num}_R{session - 5}_{trial_num}"
                    trial_data = data[SIGNAL_ROWS, onset:onset + TRIAL_SAMPLES]
                    save_trial_csv(participant_out_dir / f"{name}.csv", trial_data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cut MFSSVEP CSV recordings into per-trial CSV files.")
    parser.add_argument("--input-dir", default="data_in_csv", help="Directory containing Pxx_Sesy.csv files")
    parser.add_argument("--output-dir", default="Data_trials_csv", help="Directory for per-trial CSV outputs")
    parser.add_argument("--participants", default="1-35", help="Comma-separated participants or ranges, e.g. 1,3,5-8")
    parser.add_argument("--sessions", default="1-9", help="Comma-separated sessions or ranges, e.g. 1,2-5")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    participants = parse_selection(args.participants)
    sessions = parse_selection(args.sessions)
    check_participants(participants)
    check_sessions(sessions)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for participant in participants:
        cut_trials(participant, sessions, input_dir, output_dir)


if __name__ == "__main__":
    main()