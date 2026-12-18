from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import zipfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
EXPERIMENTS = PROJECT / "experiments"
FINAL_RESULT_ROOTS = [
    EXPERIMENTS / "results" / "sib-confirmatory-journal-v1",
    EXPERIMENTS / "results" / "masakha-journal-suite-v1",
    EXPERIMENTS / "results" / "masakha-final-heldout-30seed-v2",
    EXPERIMENTS / "results" / "sensitivity-panel-v1",
    EXPERIMENTS / "results" / "sensitivity-panel-v2",
    EXPERIMENTS / "results" / "masakha-support-audit-v1",
    EXPERIMENTS / "results" / "third-encoder-panel-v1",
    EXPERIMENTS / "results" / "marc-smoke-v1",
    EXPERIMENTS / "results" / "marc-distinct-smoke-v1",
    EXPERIMENTS / "results" / "xglue-prospective-v1",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect() -> list[Path]:
    files = [PROJECT / "main.tex"]
    files.extend((EXPERIMENTS / "src").glob("*.py"))
    files.extend(EXPERIMENTS.glob("*.md"))
    files.extend(EXPERIMENTS.glob("*.txt"))
    files.extend(EXPERIMENTS.glob("*.ps1"))
    if (EXPERIMENTS / "protocol").exists():
        files.extend(path for path in (EXPERIMENTS / "protocol").rglob("*") if path.is_file())
    if (EXPERIMENTS / "protocols").exists():
        files.extend(path for path in (EXPERIMENTS / "protocols").rglob("*") if path.is_file())
    files.extend((PROJECT / "images").glob("*"))
    files.extend((PROJECT / "output" / "pdf").glob("*.pdf"))
    if (PROJECT / "SUBMISSION_READINESS.md").exists():
        files.append(PROJECT / "SUBMISSION_READINESS.md")
    for supplement in [PROJECT / "supplement.tex", PROJECT / "supplement_results.tex"]:
        if supplement.exists():
            files.append(supplement)
    for root in FINAL_RESULT_ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {
                ".csv",
                ".json",
                ".tex",
                ".md",
                ".png",
                ".pdf",
            }:
                files.append(path)
    return sorted(set(files))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the review artifact without model/data caches")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "output" / "reproducibility" / "LBA-SC-review-artifact.zip",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    files = collect()
    manifest = []
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(PROJECT).as_posix()
            archive.write(path, relative)
            manifest.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)})
        archive.writestr(
            "ARTIFACT-CHECKSUMS.json",
            json.dumps(
                {
                    "artifact_scope": "source, manifests, configurations, final tabular results, and figures",
                    "excluded": [
                        "licensed dataset text",
                        "downloaded encoder weights",
                        "embedding caches",
                    ],
                    "files": manifest,
                },
                indent=2,
            ),
        )
        package_names = [
            "datasets",
            "hdbscan",
            "matplotlib",
            "numpy",
            "pandas",
            "scikit-learn",
            "scipy",
            "sentence-transformers",
            "torch",
            "transformers",
        ]
        versions = {}
        for package in package_names:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "not detected"
        archive.writestr(
            "ENVIRONMENT.json",
            json.dumps(
                {
                    "python": sys.version,
                    "platform": platform.platform(),
                    "packages": versions,
                    "note": "Model and dataset revisions are recorded in task config/dataset JSON files.",
                },
                indent=2,
            ),
        )
    print(
        f"Wrote {args.output.name} with {len(files)} files "
        f"({args.output.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()

