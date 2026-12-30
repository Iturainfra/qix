#!/usr/bin/env python3
"""Copy the licence texts of every Rust package built into one desktop program.

    collect_rust_licenses.py <cargo package, e.g. qix-cli> <output dir>

One folder per package: PACKAGE.txt (version, declared licence, source) and the licence files the package
ships. Some packages ship none. For one that offers Apache-2.0 or MIT, the standard text from
desktop/app/bundle/licenses goes in, with the package's authors above it. Any other package without a text
stops the build.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

DESKTOP = Path(__file__).resolve().parent.parent / "desktop"
STANDARD = DESKTOP / "app" / "bundle" / "licenses"
TARGET = "aarch64-apple-darwin"
TEXT_NAME = re.compile(r"(licen[sc]e|copying|notice|unlicense)", re.IGNORECASE)


def cargo(*args):
    return subprocess.run(["cargo", *args], cwd=DESKTOP, check=True, stdout=subprocess.PIPE, text=True).stdout


def standard_text(licence):
    """The standard licence to ship for a declared expression: Apache-2.0 if offered, else MIT, else None."""
    # "A AND B" needs both texts, so it never takes the shortcut.
    if re.search(r"\bAND\b", licence):
        return None
    offered = {part.strip(" ()") for part in re.split(r"\bOR\b|/", licence)}
    return next((name for name in ("Apache-2.0", "MIT") if name in offered), None)


def collect(program, out):
    """Write the folders under `out`; return the packages with no text to ship."""
    tree = cargo("tree", "--locked", "-p", program, "-e", "normal", "--target", TARGET, "--prefix", "none",
                 "--format", "{p}")
    wanted = {tuple(line.split()[:2]) for line in tree.splitlines() if line and not line.startswith("qix-")}
    if not wanted:
        raise SystemExit(f"::error::cargo named no packages for {program}")
    metadata = json.loads(cargo("metadata", "--locked", "--format-version", "1", "--filter-platform", TARGET))
    missing = []
    for package in metadata["packages"]:
        name, version = package["name"], package["version"]
        if (name, f"v{version}") not in wanted:
            continue
        folder = out / f"{name}-{version}"
        folder.mkdir(parents=True, exist_ok=True)
        licence = package["license"] or ""
        origin = package["repository"] or f"https://crates.io/crates/{name}"
        (folder / "PACKAGE.txt").write_text(f"{name} {version}\nLicence: {licence}\nSource: {origin}\n")
        texts = [f for f in Path(package["manifest_path"]).parent.iterdir()
                 if f.is_file() and TEXT_NAME.match(f.name)]
        for text in texts:
            shutil.copyfile(text, folder / text.name)
        if texts:
            continue
        standard = standard_text(licence)
        if standard is None:
            missing.append(f"{name}-{version} ({licence or 'no licence named'})")
            continue
        authors = ", ".join(re.sub(r"\s*<[^>]*>", "", a) for a in package["authors"]) or f"the {name} authors"
        (folder / f"LICENSE-{standard}.txt").write_text(
            f"Copyright (c) {authors}\n\n" + (STANDARD / f"{standard}.txt").read_text())
    return missing


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <cargo package> <output dir>")
    without_text = collect(sys.argv[1], Path(sys.argv[2]).resolve())
    if without_text:
        sys.exit("::error::no licence text to ship for: " + ", ".join(without_text))
