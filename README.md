# Tureis · SenSys 2027 artifact

Alireza Borhani, Vafa Andalibi, and Bahar Asgari. *Tureis: Transformer-based Unified Resilience for IoT Devices in Smart Homes*. SenSys ’27. DOI 10.1145/3862575.3862836.

For a Git checkout, install Git LFS and run `git lfs pull` from the repository root before building or verifying. This retrieves the packaged `Datasets/HH102.csv`.

## Run with Docker

Use Docker with Linux x86-64 containers. The build downloads the base image and pinned wheels. The image includes the datasets, scenarios, checkpoints and thresholds for offline execution. Allow about 1.9 GB for the image, plus space for the build cache and saved runs. Validation used one logical CPU, a 4 GiB memory limit and a 512 MiB temporary filesystem per container on an Intel Core i7-12700H. A GPU is unnecessary.

From the extracted artifact directory, run the following in a POSIX shell. The `tureis` function starts a clean container for each command. Only the host `runs/` directory is mounted, and its contents persist after exit. Use the same user for every stage writing to a given output directory.

```sh
docker build --platform linux/amd64 -t tureis-sensys2027:cpu .
mkdir -p runs
tureis() {
  docker run --rm --pull=never --network none --read-only --tmpfs /tmp:rw,size=512m \
    --cpus 1 --memory 4g --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$PWD/runs,dst=/artifact/runs" tureis-sensys2027:cpu "$@"
}
tureis verify
tureis evaluate --home HouseA --save-results --output-dir runs/housea
tureis evaluate --home all --save-results --output-dir runs/all
```

Verification checks 954 manifest entries and reports NumPy 2.3.5, pandas 2.2.3 and PyTorch 2.9.1+cpu. The HouseA replay writes summary and per-fault-type CSVs under `runs/housea/evaluation/Tureis results/`. Expected localization F1 is 100.00% for single failures and 94.74% for multiple failures. Mean multi-failure localization time is 12.08 minutes.

To rebuild HouseA from its saved scenarios, run these stages in order. Features, models, thresholds and evaluation CSVs are saved in separate subdirectories of `runs/study/`. Use a fresh output parent when repeating a writing stage.

```sh
tureis features --home HouseA --output-dir runs/study
tureis train --home HouseA --data-dir runs/study/features --output-dir runs/study
tureis calibrate --home HouseA --data-dir runs/study/features --model-dir runs/study/models --output-dir runs/study
tureis evaluate --home HouseA --data-dir runs/study/features --model-dir runs/study/models \
  --threshold-dir runs/study/thresholds --save-results --output-dir runs/study
```

Measured wall times, including container startup, were 3.4 s for verification, 6.3 s for pretrained HouseA evaluation and 18.6 s for pretrained evaluation of all five homes. HouseA saved-scenario feature extraction took 8.9 s, training for 30 epochs took 170 s and calibration took 4.7 s. Some validation runs shared the host.

## Evaluate the pretrained models

Extract the complete package and open a terminal beside this README. The original replay used Python 3.12 on Linux with CPU PyTorch. The CLI also runs on Windows with Python 3.13. Use a writable temporary directory for archive extraction. The first command needs only Python.

```sh
python run_tureis.py verify --integrity-only
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r requirements.txt
python run_tureis.py verify
python run_tureis.py evaluate --home HouseA
python run_tureis.py evaluate --home all --save-results --output-dir runs/replay
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The default evaluation reads the frozen features, pretrained checkpoint and saved per-sensor thresholds for each selected home. HouseA yields 100.00% single-failure localization F1, 94.74% multi-failure localization F1, and 12.1 minutes mean multi-failure localization time.

## Rebuild features, train, calibrate and evaluate

Each command is a separate process. The following sequence uses one home throughout. Omit `--home HouseA` throughout to run all five. For saved fault scenarios, use the first feature command. For fresh injections, use the second and substitute `runs/fresh/features` as the data directory in subsequent commands.

```sh
python run_tureis.py features --home HouseA --output-dir runs/study
python run_tureis.py features --home HouseA --fault-scenarios fresh --output-dir runs/fresh

python run_tureis.py train --home HouseA --data-dir runs/study/features --output-dir runs/study
python run_tureis.py evaluate --home HouseA --data-dir runs/study/features --model-dir runs/study/models

python run_tureis.py calibrate --home HouseA --data-dir runs/study/features --model-dir runs/study/models --output-dir runs/study
python run_tureis.py evaluate --home HouseA --data-dir runs/study/features --model-dir runs/study/models --threshold-dir runs/study/thresholds --save-results --output-dir runs/study
```

`train` reads only the train/validation feature matrix and writes new weights and their calibration thresholds. It works with all checkpoints and test segments absent. `calibrate` needs the matrix and the selected checkpoint. These commands recompute thresholds during pretrained evaluation and reuse them in a second run.

```sh
python run_tureis.py evaluate --home HouseA --alpha 0.2 --recompute-thresholds --output-dir runs/adjusted
python run_tureis.py evaluate --home HouseA --alpha 0.2 --threshold-dir runs/adjusted/evaluation
```

## Command-line arguments

`python run_tureis.py --help` lists the stages. Add `--help` after a stage for its options. Relative input and output arguments resolve from the current working directory. Defaults below are relative to the installed artifact.

| Option | Stages | Meaning and default |
| :---- | :---- | :---- |
| `--home HOME` | features, train, calibrate, evaluate | One of Tulum, HouseA, Atmo1, Tokyo, HH102, or `all` (default). All-home runs follow the listed order. |
| `--output-dir DIR` | All experimental stages | Parent for stage outputs. Default `runs/`. A print-only evaluation creates no output directory. |
| `--data-dir DIR` | features (saved), train, calibrate, evaluate | Root containing `table3/` or `table3.zip`. Default `experiment_data/`. An unpacked tree takes precedence. |
| `--raw-dir DIR` | features | Raw event logs named `<Home>.csv`. Default `Datasets/`. |
| `--fault-scenarios saved|fresh` | features | Default `saved` requires complete raw scenarios and labels. `fresh` generates both before extracting features. |
| `--seed N` | features (fresh) | Fault-injection seed for Tulum, HouseA, Atmo1 and Tokyo, from 0 to 4294967295 (default 2025). HH102 always uses 2026, including in all-home runs. |
| `--model-dir DIR` | calibrate, evaluate | Per-home model root. Default `experiment_data/`. |
| `--threshold-dir DIR` | evaluate (saved thresholds) | Per-home threshold root. Defaults to the selected model root. |
| `--recompute-thresholds` | evaluate | Compute per-sensor maxima on clean validation windows. Default off. |
| `--save-thresholds`, `--no-save-thresholds` | evaluate with recomputation | Save recomputed thresholds by default. Use the negative form for in-memory calibration. |
| `--alpha A` | evaluate | EWMA weight, `0 < A <= 1`. Defaults are Tulum and HouseA 0.12945, Atmo1 0.07, Tokyo 0.10, HH102 0.021. An override applies to every selected home. |
| `--save-results` | evaluate | Write per-home and combined metric CSVs. Default off. |
| `--integrity-only` | verify | Check the inventory, byte lengths and SHA-256 digests. Default verification also imports NumPy, pandas and PyTorch and checks their pinned versions. |
| `-h`, `--help` | Launcher and every stage | Print help and exit. |

## Inputs and outputs

| Location | Contents |
| :---- | :---- |
| `Datasets/` | Five raw event CSVs. The feature notebook accepts `timestamp` or `date` and `time`, plus `ID` and numeric `data`. |
| `experiment_data/table3.zip` | 915 files. Each home has one 600-hour train/validation matrix, 30 six-hour segments in each of three conditions, their feature matrices, and two ground-truth JSONs. |
| `experiment_data/<home>/Intermediate/` | Frozen per-minute count caches. Empty numeric caches for HouseA and Atmo1 reflect their binary-only sensors. |
| `experiment_data/<home>/Tureis training/` | Original `.pt` checkpoint and `.npy` threshold vector. |
| `<output-dir>/features/` | Raw scenarios, ground truth and feature matrices in `table3/<home>/`. Count caches in `<home>/Intermediate/`. Pass this root to `--data-dir`. |
| `<output-dir>/models/`, `<output-dir>/thresholds/` | Training and independent calibration outputs, respectively. Each uses `<home>/Tureis training/`. Keep each generated threshold vector with its matching JSON, which records the model digest and ordered features. |
| `<output-dir>/evaluation/` | Recomputed thresholds when saved. Metric CSVs appear in `<home>/Tureis training/results/` and `Tureis results/` when requested. |

Here `<home>` is lowercase. Each stage publishes its output after all selected homes finish. A repeated writing stage needs a new output parent. Place custom runs outside the distribution or under `runs/` to keep the package inventory clean. Both scripts work with a read-only artifact when the output and temporary directories are writable.

## Reproducibility and notebooks

Open either notebook in the artifact folder and run its cells in order. On Colab the default Drive folder is `MyDrive/IoTJ SI/Tureis_SenSys2027_Artifact`. For another location, set `ARTIFACT_ROOT` before the first code cell. Both notebooks work with the shipped inputs. The CLI executes their code cells and uses their configuration values. For changes beyond the documented flags, edit the configuration cells in a separate experimental copy and retrain when the model or feature representation changes.

The feature stage uses the original 500-hour statistics window, 600-hour train/validation span and one-minute feature intervals. Training uses the first 30,000 rows, validation the next 6,000, with five-minute windows, batch size 64, learning rate 0.0003, masking ratio 0.5 and 30 epochs. Calibration uses unsmoothed validation residuals. EWMA alpha affects runtime evaluation only.

Fresh fault injection resets Python's and NumPy's random generators for each home. With the same inputs, software and seed, a home produces identical files alone or in a group. In testing, the default seeds reproduced the archived fault labels and feature matrices for Tulum, Tokyo and HH102, with minor rounding differences in some raw Tokyo and HH102 readings. HouseA and Atmo1 produce different fresh faults because their archived labels match the earlier run that shared a random sequence across homes. Use `--fault-scenarios saved` to rebuild features for the archived faults.

Training is unseeded. New weights, recalibrated thresholds and metrics can vary with the run, numerical libraries and platform. Use frozen inputs, weights and thresholds for the reported replay.

The artifact results are broadly consistent with the paper’s findings, with average detection and localization F1 scores differing by less than 2.5 percentage points across all evaluated settings. Exact numerical agreement is not necessarily expected due to the stochastic nature of model initialization, training, and fault injection. Repeated independent runs and aggregation of their results can provide more statistically representative performance estimates. To facilitate reproducible evaluation, we provide pretrained models, fixed fault scenarios, and calibration thresholds. A detailed numerical comparison is available in [Paper comparisons](PAPER_COMPARISON.csv).

`MANIFEST.csv` covers every distributed file and every non-directory ZIP member, including logical and stored paths, size, SHA-256 and provenance. It omits itself. Verification checks any unpacked member copies and excludes `runs/`, the root `.venv/` and `.git/`, interpreter `__pycache__/` directories, and Windows `desktop.ini` folder metadata. The existing `python verify_package.py` command performs the integrity check independently. Add `--dependencies` to check the runtime as well.