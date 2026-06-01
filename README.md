# MFSSVEP CSV Processing and FFT Baseline

This repository contains a simple Python pipeline for working with the Multi-Frequency Steady-State Visual Evoked Potential dataset.

The current workflow does the following:

1. Reads raw session CSV files from `data_in_csv/`
2. Cuts each continuous session into trial-level CSV files
3. Removes the first row of each trial because it is the time axis
4. Computes FFT amplitude spectra from the remaining 6 EEG rows
5. Builds a simple feature vector from selected frequency bins and harmonics
6. Uses the `T` value in the trial filename as the class label
7. Trains a baseline classifier and reports cross-validation accuracy

This is a baseline implementation meant to run the full pipeline end-to-end. It is useful for verification and experimentation, but it is not a final SSVEP benchmark.

## Files

- `dataset_processData.m`: Matlab script that cuts the original MAT sessions into trial MAT files
- `process_csv_trials.py`: cuts raw session CSV files into per-trial CSV files
- `train_fft_classifier.py`: extracts FFT features and trains a classifier
- `run_full_pipeline.py`: one-command entrypoint for the full process
- `mat_data/`: raw MAT session files used by `dataset_processData.m`
- `data_in_csv/`: raw CSV session files
- `reports/`: generated JSON evaluation reports

## Python Environment

The workspace already contains a virtual environment in `.venv`.

Use the interpreter directly:

```bash
cd .
.venv/bin/python --version
```

If you need to reinstall dependencies manually, the scripts currently rely on these packages:

- `numpy`
- `scipy`
- `scikit-learn`
- `openpyxl`
- `pypdf`
- `h5py`

Example install command:

```bash
cd .
.venv/bin/pip install numpy scipy scikit-learn openpyxl pypdf h5py
```

## Quick Start

If you want to run the Matlab preprocessing script, keep the original session MAT files in `mat_data/`. The script now resolves both input and output folders relative to its own location, so it does not depend on Matlab's current working directory.

Run the full pipeline on a small subset first:

```bash
cd .
.venv/bin/python run_full_pipeline.py --mode small
```

This uses:

- participants `1-3`
- sessions `1-9`
- a smaller cross-validation setup for a quick check

The report is written to:

- `reports/fft_small_report.json`

## Run the Full Pipeline

To process all participants and all sessions:

```bash
cd .
.venv/bin/python run_full_pipeline.py --mode full
```

This will:

- cut trials into `Data_trials_csv_eval_full/`
- train the FFT baseline classifier
- save the report to `reports/fft_full_report.json`

## Reuse Existing Trial Files

If the trial CSV files have already been generated, skip the cutting step:

```bash
cd .
.venv/bin/python run_full_pipeline.py --mode small --skip-cutting --trial-dir Data_trials_csv_eval_small
```

## Run Only Trial Cutting

If you only want to cut the raw session CSV files into trials:

```bash
cd .
.venv/bin/python process_csv_trials.py --participants 1-35 --sessions 1-9 --output-dir Data_trials_csv
```

Each output trial file is a matrix with shape `7 x 2560`:

- row 1: time axis
- rows 2-7: EEG data used by the FFT pipeline

## Run Only FFT Classification

If trial files already exist and you only want to run the classifier:

```bash
cd .
.venv/bin/python train_fft_classifier.py --skip-cutting --trial-dir Data_trials_csv_eval_full
```

## Main Command-Line Options

### `run_full_pipeline.py`

- `--mode small|full`: choose a quick test run or a full run
- `--input-dir`: raw session CSV directory
- `--trial-dir`: directory for generated or reused trial CSV files
- `--participants`: participant range such as `1-35` or `1-3`
- `--sessions`: session range such as `1-9` or `2-5`
- `--skip-cutting`: reuse existing trial files
- `--classifier lda|logreg`: classifier choice
- `--cv-splits`: number of cross-validation folds
- `--report-json`: custom path for the JSON report

### `train_fft_classifier.py`

- `--harmonics`: number of harmonics to include in the feature set
- `--peaks-per-label`: number of dominant peaks estimated per label
- `--min-freq`: lower frequency bound for peak search
- `--max-freq`: upper frequency bound for peak search
- `--min-peak-separation`: minimum spacing between selected peaks
- `--freq-map-json`: optional explicit frequency map JSON file

## Output Interpretation

The JSON report includes:

- `labels`: label set used for classification, for example `T1`, `T21`, `T22`, `T23`, `T31`, `T32`
- `label_counts`: number of trial files per label
- `fold_accuracies`: accuracy for each cross-validation fold
- `mean_accuracy`: average accuracy across folds
- `feature_frequencies_hz`: frequency bins actually used as FFT features in that fold
- `estimated_label_frequencies_hz`: automatically estimated dominant frequencies for each label in that fold

`fold` means one cross-validation split. With `cv_splits = 5`, the pipeline trains and evaluates 5 times, each time holding out a different test subset.

## Notes

- This baseline does not use an official stimulus-frequency table. If no explicit frequency map is provided, it estimates dominant frequencies from the training data in each fold.
- Because of that, reported accuracy should be treated as a simple baseline rather than a final experimental result.
- For stronger SSVEP performance, a better next step would be to add an explicit frequency map or replace this baseline with FBCCA or TRCA.