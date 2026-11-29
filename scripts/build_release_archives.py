# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build deterministic, clean-room arXiv and JOSS release archives in ``dist/``.

This script is strictly local (zero network uploads). It:
  1. Compiles ``paper/main.tex`` with ``tectonic`` in an isolated temp directory
     to produce a clean ``main.bbl``.
  2. Packages ``dist/laya-system1-arxiv.tar.gz`` (``main.tex``, ``main.bbl``,
     ``LICENSE``) with normalized tar metadata (uid=0, gid=0, mtime=0, empty
     user/group names) and verifies standalone compilation from the unpacked
     archive.
  3. Packages ``dist/laya-system1-joss.tar.gz`` (``paper/paper.md``,
     ``paper/references.bib``, ``CITATION.cff``, ``LICENSE``, ``DATA_LICENSE``,
     ``CONTRIBUTING.md``, ``README.md``) with normalized tar metadata.
  4. Scans every archived text member against public-boundary hygiene patterns.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
DIST_DIR = ROOT / "dist"


def _find_tectonic() -> str:
    found = shutil.which("tectonic")
    if found:
        return found
    cargo_bin = Path.home() / ".cargo" / "bin" / "tectonic.exe"
    if cargo_bin.is_file():
        return str(cargo_bin)
    cargo_bin_unix = Path.home() / ".cargo" / "bin" / "tectonic"
    if cargo_bin_unix.is_file():
        return str(cargo_bin_unix)
    raise FileNotFoundError("tectonic executable not found in PATH or ~/.cargo/bin")


def _write_deterministic_tar_gz(output_path: Path, files: list[tuple[str, bytes]]) -> str:
    """Create a reproducible .tar.gz with stripped owner/timestamp metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        output_path.open("wb") as raw_fh,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh,
        tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.PAX_FORMAT) as tf,
    ):
        for arcname, data in sorted(files, key=lambda item: item[0]):
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(data))
    return hashlib.sha256(output_path.read_bytes()).hexdigest()


def _check_archive_hygiene(archive_name: str, files: list[tuple[str, bytes]]) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_public_boundary as boundary

    patterns = boundary._load_patterns()
    violations: list[str] = []
    for arcname, raw in files:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for rule_name, pattern in patterns:
            for match in pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                violations.append(
                    f"{archive_name}:{arcname}:{line_no} [{rule_name}] matched {match.group(0)!r}"
                )
    if violations:
        raise RuntimeError("Archive hygiene check failed:\n  - " + "\n  - ".join(violations))


def build_archives(tectonic_bin: str | None = None, verify_standalone: bool = True) -> dict[str, str]:
    tec = tectonic_bin or _find_tectonic()
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    main_tex = (PAPER_DIR / "main.tex").read_bytes().replace(b"\r\n", b"\n")
    refs_bib = (PAPER_DIR / "references.bib").read_bytes().replace(b"\r\n", b"\n")

    with tempfile.TemporaryDirectory(prefix="laya_arxiv_build_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "main.tex").write_bytes(main_tex)
        (tmp_dir / "references.bib").write_bytes(refs_bib)

        res = subprocess.run(
            [tec, "-X", "compile", "main.tex", "--keep-intermediates"],
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"tectonic build failed:\n{res.stdout}\n{res.stderr}")
        bbl_path = tmp_dir / "main.bbl"
        if not bbl_path.is_file():
            raise RuntimeError("tectonic did not emit main.bbl")
        main_bbl = bbl_path.read_bytes().replace(b"\r\n", b"\n")

    arxiv_members: list[tuple[str, bytes]] = [
        ("main.tex", main_tex),
        ("main.bbl", main_bbl),
        ("references.bib", (ROOT / "paper" / "references.bib").read_bytes().replace(b"\r\n", b"\n")),
        ("LICENSE", (ROOT / "LICENSE").read_bytes().replace(b"\r\n", b"\n")),
    ]
    _check_archive_hygiene("laya-system1-arxiv.tar.gz", arxiv_members)
    arxiv_tar = DIST_DIR / "laya-system1-arxiv.tar.gz"
    arxiv_sha = _write_deterministic_tar_gz(arxiv_tar, arxiv_members)

    if verify_standalone:
        with tempfile.TemporaryDirectory(prefix="laya_arxiv_verify_") as vtmp:
            vdir = Path(vtmp)
            with tarfile.open(arxiv_tar, mode="r:gz") as tf:
                tf.extractall(vdir, filter="data")
            # Compile strictly from unpacked archive
            vres = subprocess.run(
                [tec, "-X", "compile", "main.tex"],
                cwd=str(vdir),
                capture_output=True,
                text=True,
                check=False,
            )
            combined = (vres.stdout or "") + "\n" + (vres.stderr or "")
            if vres.returncode != 0:
                raise RuntimeError(f"Standalone arXiv archive compilation failed:\n{combined}")
            if "Overfull \\hbox" in combined or "Underfull \\hbox" in combined:
                raise RuntimeError(f"Standalone arXiv build emitted box warnings:\n{combined}")
            if "Empty thebibliography" in combined or "undefined" in combined:
                raise RuntimeError(f"Standalone arXiv build emitted citation warnings:\n{combined}")
            if not (vdir / "main.pdf").is_file():
                raise RuntimeError("Standalone arXiv archive did not produce main.pdf")

    joss_rel_paths = [
        "paper/paper.md",
        "paper/references.bib",
        "CITATION.cff",
        "LICENSE",
        "DATA_LICENSE",
        "CONTRIBUTING.md",
        "README.md",
    ]
    joss_members: list[tuple[str, bytes]] = [
        (rel, (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")) for rel in joss_rel_paths
    ]
    _check_archive_hygiene("laya-system1-joss.tar.gz", joss_members)
    joss_tar = DIST_DIR / "laya-system1-joss.tar.gz"
    joss_sha = _write_deterministic_tar_gz(joss_tar, joss_members)

    return {
        "arxiv_archive": str(arxiv_tar),
        "arxiv_sha256": arxiv_sha,
        "joss_archive": str(joss_tar),
        "joss_sha256": joss_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build clean-room arXiv and JOSS archives in dist/.")
    parser.add_argument("--no-verify", action="store_true", help="Skip standalone arXiv compile check.")
    args = parser.parse_args()

    out = build_archives(verify_standalone=not args.no_verify)
    print(f"ARXIV ARCHIVE OK: {Path(out['arxiv_archive']).name} (sha256={out['arxiv_sha256'][:16]}...)")
    print(f"JOSS  ARCHIVE OK: {Path(out['joss_archive']).name} (sha256={out['joss_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
