"""Run Tureis experiments using the two scientific notebooks."""
import argparse
from contextlib import contextmanager, nullcontext
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
HOMES = ("Tulum", "HouseA", "Atmo1", "Tokyo", "HH102")
NOTEBOOKS = {
    "features": "Tureis_Feature_Extraction_and_Fault_Injection.ipynb",
    "model": "Tureis_Training_and_Evaluation.ipynb",
}


@contextmanager
def segment_inputs(base, homes, stage):
    """Use the supplied table3 tree, or materialize the needed ZIP members temporarily."""
    if (base / "table3").is_dir():
        yield base / "table3"
        return
    archive = base / "table3.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"Expected a table3 directory or table3.zip in {base}")
    selected = {home.lower() for home in homes}
    with tempfile.TemporaryDirectory(prefix="tureis-input-") as tmp, zipfile.ZipFile(archive) as packed:
        for item in packed.infolist():
            parts = item.filename.split("/")
            if item.is_dir() or len(parts) != 3 or parts[:1] != ["table3"] or parts[1] not in selected:
                continue
            name = parts[2]
            if Path(name).name != name or "\\" in name or ":" in name or name in (".", ".."):
                raise ValueError(f"Unexpected archive member {item.filename}")
            is_feature = "_preprocessed_" in name
            if stage == "features" and is_feature:
                continue
            if stage in ("train", "calibrate") and "_preprocessed_trainval_" not in name:
                continue
            if stage == "evaluate" and not (is_feature or name.endswith(".json")):
                continue
            target = Path(tmp, *parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with packed.open(item) as source, target.open("xb") as dest:
                shutil.copyfileobj(source, dest)
        yield Path(tmp) / "table3"


@contextmanager
def stage_output(parent, stage, input_dirs):
    """Publish a complete stage in one rename, with no writes to its inputs."""
    parent = Path(parent).resolve()
    dest = parent / stage
    for protected in (ROOT / "experiment_data", ROOT / "Datasets", *input_dirs):
        if protected is not None and dest.resolve().is_relative_to(Path(protected).resolve()):
            raise ValueError(f"Output {dest} overlaps input {protected}. Choose another --output-dir.")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"{dest} already exists. Choose another --output-dir for this run.")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=f".{stage}-") as tmp:
        staged = Path(tmp) / stage
        staged.mkdir()
        yield staged
        staged.rename(dest)
    print(f"Saved {stage} to {dest}")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache
def frozen_hashes():
    with (ROOT / "MANIFEST.csv").open(encoding="utf-8", newline="") as stream:
        return {r["logical_path"]: r["sha256"] for r in csv.DictReader(stream)}


def is_frozen(path, logical_path):
    return sha256(path) == frozen_hashes().get(logical_path.as_posix())


def prepare_features(scope):
    data, raw, parent = (scope[k] for k in ("DATA_DIR", "RAW_DATA_DIR", "OUTPUT_DIR"))
    datasets = scope["DATASETS"]
    fresh = scope["FRESH_FAULTS"]
    inputs = nullcontext(None) if fresh else segment_inputs(data, datasets, "features")
    with inputs as segments, stage_output(parent, "features", [raw, data]) as dest:
        for name, raw_file in datasets.items():
            slug = name.lower()
            raw_file = Path(raw_file)
            if not raw_file.is_file():
                raise FileNotFoundError(f"Missing raw event log: {raw_file}")
            if not fresh:
                folder = segments / slug
                if not scope["_saved_test_segments_complete"](folder, slug):
                    raise FileNotFoundError(f"Missing saved scenarios and ground truth in {folder}")
                out = dest / "table3" / slug
                out.mkdir(parents=True)
                for path in scope["scenario_files"](folder, slug):
                    shutil.copyfile(path, out / path.name)
            # The distributed count caches describe only the corresponding frozen raw log.
            if is_frozen(raw_file, Path("Datasets") / f"{name}.csv"):
                for kind in ("binary", "numeric"):
                    rel = Path(slug, "Intermediate", f"{slug}_{kind}_sensor_counts.csv")
                    cache = ROOT / "experiment_data" / rel
                    if cache.is_file() and is_frozen(cache, Path("experiment_data") / rel):
                        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(cache, dest / rel)
            print(f"Processing {name} ({'fresh' if fresh else 'saved'} scenarios)")
            scope["run_for_dataset"](name, raw_file, dest)


def run_models(scope):
    stage = scope["STAGE"]
    if stage not in ("train", "calibrate", "evaluate"):
        raise ValueError(f"Unknown model stage {stage!r}")
    data, models, thresholds = (scope[k] for k in ("DATA_DIR", "CHECKPOINT_ROOT", "THRESHOLD_ROOT"))
    thresholds = thresholds or models
    save = stage != "evaluate" or scope["SAVE_RESULTS"] or (scope["RECOMPUTE_VAL_MAX"] and scope["SAVE_VAL_MAX"])
    destination = {"train": "models", "calibrate": "thresholds", "evaluate": "evaluation"}[stage]
    output = stage_output(scope["OUTPUT_DIR"], destination, [data, models, thresholds]) if save else nullcontext(None)
    with segment_inputs(data, scope["DATASETS"], stage) as segments, output as dest:
        for name in scope["DATASETS"]:
            scope["run_for_dataset"](name, segments, models, thresholds, dest)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = p.add_subparsers(dest="stage", required=True, metavar="STAGE")
    descriptions = {
        "features": "Extract features from saved or freshly generated fault scenarios.",
        "train": "Train from scratch and save new weights and validation thresholds.",
        "calibrate": "Compute and save thresholds for an existing model.",
        "evaluate": "Evaluate a model on clean, single-fault and multi-fault segments.",
        "verify": "Verify the package inventory, checksums and pinned dependencies.",
    }
    for stage, description in descriptions.items():
        s = commands.add_parser(stage, help=description, description=description, allow_abbrev=False)
        if stage == "verify":
            s.add_argument("--integrity-only", action="store_true", help="Skip dependency checks (default: check both).")
            continue
        s.add_argument("--home", choices=(*HOMES, "all"), default="all", help="Dataset to process (default: all).")
        s.add_argument("--data-dir", type=Path, help="Input root containing table3/ or table3.zip (default: packaged experiment_data/).")
        s.add_argument("--output-dir", type=Path, help="Parent for a new stage directory (default: runs/ beside this script).")
        if stage == "features":
            s.add_argument("--raw-dir", type=Path, help="Raw <home>.csv directory (default: packaged Datasets/).")
            s.add_argument("--fault-scenarios", choices=("saved", "fresh"), default="saved", help="Reuse raw scenarios and labels or generate new ones (default: saved).")
            s.add_argument("--seed", type=int, help="Fresh fault-injection seed for Tulum, HouseA, Atmo1 and Tokyo "
                           "(0 through 4294967295, default 2025). HH102 always uses 2026, including in all-home runs.")
        if stage in ("calibrate", "evaluate"):
            s.add_argument("--model-dir", type=Path, help="Root containing per-home checkpoints (default: packaged experiment_data/).")
        if stage == "evaluate":
            s.add_argument("--threshold-dir", type=Path, help="Root containing per-home thresholds (default: model directory).")
            s.add_argument("--recompute-thresholds", action="store_true", help="Calibrate on the clean validation split (default: load saved thresholds).")
            s.add_argument("--save-thresholds", action=argparse.BooleanOptionalAction, default=None, help="Persist recomputed thresholds (default: enabled when recomputing).")
            s.add_argument("--alpha", type=float, help="EWMA current-residual weight, 0 < alpha <= 1 (default: notebook value for each home).")
            s.add_argument("--save-results", action="store_true", help="Write per-home and combined metric CSVs (default: print only).")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.stage == "features":
        if args.data_dir is not None and args.fault_scenarios == "fresh":
            p.error("--data-dir selects saved scenarios. Use --raw-dir for fresh fault injection.")
        if args.seed is not None and (args.fault_scenarios != "fresh" or not 0 <= args.seed < 2**32):
            p.error("--seed requires --fault-scenarios fresh and an integer from 0 through 4294967295")
    if args.stage == "evaluate":
        if args.alpha is not None and not 0 < args.alpha <= 1:
            p.error("--alpha must satisfy 0 < alpha <= 1")
        if args.threshold_dir is not None and args.recompute_thresholds:
            p.error("--threshold-dir selects saved thresholds and cannot be combined with --recompute-thresholds")
        if args.save_thresholds is not None and not args.recompute_thresholds:
            p.error("--[no-]save-thresholds requires --recompute-thresholds")
    try:
        if args.stage == "verify":
            from verify_package import verify
            return verify(check_dependencies=not args.integrity_only)
        notebook = ROOT / NOTEBOOKS["features" if args.stage == "features" else "model"]
        scope = {"__name__": "tureis_notebook", "ARTIFACT_ROOT": ROOT}
        for index, cell in enumerate(json.loads(notebook.read_bytes())["cells"]):
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), f"{notebook.name} cell {index}", "exec"), scope)
        if args.home != "all":
            if args.stage == "features":
                scope["DATASETS"] = {args.home: scope["DATASETS"][args.home]}
            else:
                scope["DATASETS"] = (args.home,)
        for key, option in (("DATA_DIR", "data_dir"), ("OUTPUT_DIR", "output_dir"),
                            ("CHECKPOINT_ROOT", "model_dir"), ("THRESHOLD_ROOT", "threshold_dir")):
            value = getattr(args, option, None)
            if value is not None:
                scope[key] = value.resolve()
        if args.stage == "features":
            if args.raw_dir is not None:
                scope["RAW_DATA_DIR"] = args.raw_dir.resolve()
                scope["DATASETS"] = {h: scope["RAW_DATA_DIR"] / f"{h}.csv" for h in scope["DATASETS"]}
            scope["FRESH_FAULTS"] = args.fault_scenarios == "fresh"
            if args.seed is not None:
                if args.home == "HH102" and args.seed != scope["HH102_SEED"]:
                    p.error(f"HH102 requires seed {scope['HH102_SEED']}. Omit --seed or use that value.")
                scope["RANDOM_SEED"] = args.seed
        else:
            scope["STAGE"] = args.stage
            if args.stage == "evaluate":
                scope["SAVE_RESULTS"] = args.save_results
                scope["RECOMPUTE_VAL_MAX"] = args.recompute_thresholds
                if args.save_thresholds is not None:
                    scope["SAVE_VAL_MAX"] = args.save_thresholds
                if args.alpha is not None:
                    scope["ALPHA_BY_DATASET"] = dict.fromkeys(scope["DATASETS"], args.alpha)
        scope["main"]()
    except ImportError as exc:
        p.exit(1, f"Dependency error: {exc}. Install requirements.txt and run 'verify'.\n")
    except (OSError, ValueError, RuntimeError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        p.exit(1, f"{args.stage}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

