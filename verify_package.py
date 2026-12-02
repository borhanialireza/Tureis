"""Check distributed files, optional unpacked copies, and the versions in requirements.txt."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent


def fingerprint(stream):
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        size += len(chunk)
        digest.update(chunk)
    return size, digest.hexdigest()


def dependency_errors():
    errors = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, version = line.strip().split("==")
        try:
            actual = importlib.import_module(name).__version__
            if actual.split("+", 1)[0] != version:
                errors.append(f"{name}: expected {version}, installed {actual}")
            else:
                print(f"{name} {actual}")
        except (ImportError, OSError) as exc:
            errors.append(f"{name}=={version}: {exc}")
    if errors:
        errors.append("Install the pinned dependencies with python -m pip install -r requirements.txt.")
    return errors


def verify(check_dependencies=True):
    failures = []
    try:
        with (ROOT / "MANIFEST.csv").open(encoding="utf-8", newline="") as manifest:
            rows = list(csv.DictReader(manifest))
        expected = {row["stored_as"]: (int(row["bytes"]), row["sha256"]) for row in rows}
        logical = {row["logical_path"] for row in rows}
        if len(logical) != len(rows) or len(expected) != len(rows):
            failures.append("Duplicate manifest path")
        for row in rows:
            archive, marker, member = row["stored_as"].partition("!")
            path = (Path(archive).parent / member).as_posix() if marker else archive
            if path != row["logical_path"]:
                failures.append(f"Incorrect storage location for {row['logical_path']}")
        seen = set()

        def check(stream, key):
            if key not in expected:
                failures.append(f"Unlisted file: {key}")
            elif fingerprint(stream) != expected[key]:
                failures.append(f"Size or SHA-256 mismatch: {key}")
            seen.add(key)

        # User environments, run outputs and interpreter caches are outside the distribution.
        def walk(folder):
            for entry in folder.iterdir():
                if entry.name == "__pycache__" or entry.name.lower() == "desktop.ini":
                    continue
                if folder == ROOT and entry.name in ("runs", ".venv", ".git", "MANIFEST.csv"):
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    yield from walk(entry)
                else:
                    yield entry

        by_logical = {r["logical_path"]: r["stored_as"] for r in rows}
        for file in walk(ROOT):
            rel = file.relative_to(ROOT).as_posix()
            stored = by_logical.get(rel, rel)
            if stored != rel:
                with file.open("rb") as stream:
                    if fingerprint(stream) != expected[stored]:
                        failures.append(f"Unpacked file differs: {rel}")
                continue
            with file.open("rb") as stream:
                check(stream, rel)
            if rel == "experiment_data/table3.zip":
                with zipfile.ZipFile(file) as archive:
                    members = [m for m in archive.infolist() if not m.is_dir()]
                    for name, count in Counter(m.filename for m in members).items():
                        if count > 1:
                            failures.append(f"Duplicate archive member: {name}")
                    for member in members:
                        with archive.open(member) as stream:
                            check(stream, f"{rel}!{member.filename}")
        failures.extend(f"Missing: {key}" for key in sorted(expected.keys() - seen))
        if not failures:
            print(f"Verified {len(rows)} manifest entries, including ZIP members (byte lengths and SHA-256).")
        if check_dependencies:
            failures.extend(dependency_errors())
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        failures.append(str(exc))
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependencies", action="store_true", help="Also import and check pinned dependencies.")
    raise SystemExit(verify(check_dependencies=parser.parse_args().dependencies))

