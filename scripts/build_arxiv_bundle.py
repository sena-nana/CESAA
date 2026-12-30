#!/usr/bin/env python3
"""
Build and independently verify clean arXiv submission archives in paper/dist/:
  - cesaa_arxiv_submission.tar.gz  (LaTeX + .bbl + figures + anc/ supplement)
  - cesaa_arxiv_paper_only.tar.gz  (LaTeX + .bbl + figures only)

Uses --tmp-root (or CESAA_TMP_ROOT / system temp) for temporary build/verify work.
Never mutates paper/main.tex, paper/references.bib, or paper/supplement/.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = PAPER_DIR / "dist"
FIG_NAMES = [
    "fig_teaser_portrait.png",
    "fig_visual_main.png",
    "fig_visual_appendix.png",
    "fig_sparse_mask.png",
]
SUPP_DIR = PAPER_DIR / "supplement"

BANNED_EXTS = {".pdf", ".log", ".aux", ".blg", ".out", ".exe", ".obj", ".pdb", ".gif", ".webp", ".pyc"}
BANNED_NAMES = {"__pycache__", ".DS_Store", "Thumbs.db"}
PERSONAL_PATH_RE = re.compile(r"Users[\\/]+[^\\/]+[\\/]+|\.gemini[\\/]+antigravity|\bE:[\\/]", re.IGNORECASE)
TEXT_EXTS = {".tex", ".bib", ".bbl", ".md", ".py", ".hlsl", ".wgsl", ".h", ".hpp", ".c", ".cpp", ".bat", ".ps1", ".csv", ".json", ".txt"}


def find_tectonic(override: Path | None) -> Path:
    if override is not None:
        if not override.exists():
            raise FileNotFoundError(f"Specified tectonic executable not found: {override}")
        return override
    env_bin = os.environ.get("TECTONIC_BIN")
    if env_bin:
        p = Path(env_bin)
        if not p.exists():
            raise FileNotFoundError(f"TECTONIC_BIN not found: {p}")
        return p
    found = shutil.which("tectonic")
    if found:
        return Path(found)
    raise FileNotFoundError("Could not locate tectonic executable (pass --tectonic or set TECTONIC_BIN).")


def assert_clean_text(name: str, data: bytes, check_ascii: bool = False) -> None:
    text = data.decode("utf-8", errors="replace")
    if check_ascii:
        for i, ch in enumerate(text):
            if ord(ch) > 127:
                line = text.count("\n", 0, i) + 1
                raise ValueError(f"Non-ASCII char {ch!r} (U+{ord(ch):04X}) in {name}:{line}")
    m = PERSONAL_PATH_RE.search(text)
    if m:
        line = text.count("\n", 0, m.start()) + 1
        raise ValueError(f"Personal/forbidden path {m.group(0)!r} in {name}:{line}")


def add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tf.addfile(info, io.BytesIO(data))


def build_bbl(tectonic: Path, build_dir: Path) -> bytes:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    (build_dir / "figures").mkdir(parents=True)
    shutil.copy2(PAPER_DIR / "main.tex", build_dir / "main.tex")
    shutil.copy2(PAPER_DIR / "references.bib", build_dir / "references.bib")
    for fn in FIG_NAMES:
        shutil.copy2(PAPER_DIR / "figures" / fn, build_dir / "figures" / fn)

    proc = subprocess.run(
        [str(tectonic), "--keep-intermediates", "--keep-logs", "main.tex"],
        cwd=build_dir,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"tectonic failed building main.bbl (exit {proc.returncode}):\n{proc.stderr or proc.stdout}")
    bbl_path = build_dir / "main.bbl"
    if not bbl_path.exists():
        raise FileNotFoundError("tectonic succeeded but main.bbl was not generated.")
    return bbl_path.read_bytes()


def write_tarball(out_path: Path, bbl_bytes: bytes, include_anc: bool) -> tuple[int, int]:
    total_bytes = 0
    count = 0
    with tarfile.open(out_path, mode="w:gz", format=tarfile.GNU_FORMAT) as tf:
        for fn in ("main.tex", "references.bib"):
            data = (PAPER_DIR / fn).read_bytes()
            assert_clean_text(fn, data, check_ascii=True)
            add_bytes(tf, fn, data)
            total_bytes += len(data)
            count += 1

        assert_clean_text("main.bbl", bbl_bytes, check_ascii=True)
        add_bytes(tf, "main.bbl", bbl_bytes)
        total_bytes += len(bbl_bytes)
        count += 1

        for fn in FIG_NAMES:
            p = PAPER_DIR / "figures" / fn
            data = p.read_bytes()
            add_bytes(tf, f"figures/{fn}", data)
            total_bytes += len(data)
            count += 1

        if include_anc:
            for p in sorted(SUPP_DIR.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in BANNED_NAMES for part in p.parts):
                    continue
                if p.suffix.lower() in BANNED_EXTS:
                    continue
                rel = p.relative_to(SUPP_DIR).as_posix()
                data = p.read_bytes()
                if p.suffix.lower() in TEXT_EXTS:
                    assert_clean_text(f"anc/{rel}", data, check_ascii=False)
                add_bytes(tf, f"anc/{rel}", data)
                total_bytes += len(data)
                count += 1
    return count, total_bytes


def write_jcgt_supplement_zip(out_path: Path) -> tuple[int, int]:
    total_bytes = 0
    count = 0
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(SUPP_DIR.rglob("*")):
            if not p.is_file():
                continue
            if any(part in BANNED_NAMES for part in p.parts):
                continue
            if p.suffix.lower() in BANNED_EXTS:
                continue
            rel = p.relative_to(SUPP_DIR).as_posix()
            data = p.read_bytes()
            if p.suffix.lower() in TEXT_EXTS:
                assert_clean_text(f"supplement/{rel}", data, check_ascii=False)
            zi = zipfile.ZipInfo(filename=f"supplement/{rel}", date_time=(2026, 12, 30, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, data)
            total_bytes += len(data)
            count += 1
    return count, total_bytes


def verify_standalone_compile(tectonic: Path, tarball: Path, verify_dir: Path) -> None:
    if verify_dir.exists():
        shutil.rmtree(verify_dir)
    verify_dir.mkdir(parents=True)
    with tarfile.open(tarball, "r:gz") as tf:
        tf.extractall(verify_dir, filter="data")

    proc = subprocess.run(
        [str(tectonic), "--keep-logs", "main.tex"],
        cwd=verify_dir,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Standalone compile of {tarball.name} failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}")
    pdf_path = verify_dir / "main.pdf"
    log_path = verify_dir / "main.log"
    if not pdf_path.exists() or not log_path.exists():
        raise RuntimeError(f"Standalone compile missing main.pdf or main.log for {tarball.name}.")
    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    for line_no, line in enumerate(log_txt.splitlines(), 1):
        if line.startswith("! ") or "Undefined control sequence" in line:
            raise RuntimeError(f"TeX error in standalone compile log:{line_no}: {line}")
        if re.search(r"Reference .* undefined|Citation .* undefined|There were undefined", line):
            raise RuntimeError(f"Undefined ref/cite in standalone compile log:{line_no}: {line}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tectonic",
        type=Path,
        default=None,
        help="Path to tectonic binary (defaults to TECTONIC_BIN or PATH).",
    )
    parser.add_argument(
        "--tmp-root",
        type=Path,
        default=Path(os.environ["CESAA_TMP_ROOT"])
        if os.environ.get("CESAA_TMP_ROOT")
        else Path(tempfile.gettempdir()) / "cesaa_arxiv_build",
        help="Temporary working directory (defaults to CESAA_TMP_ROOT or system temp).",
    )
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    tectonic = find_tectonic(args.tectonic)
    build_dir = args.tmp_root / "arxiv_pkg"
    verify_dir = args.tmp_root / "arxiv_verify"
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Using tectonic: {tectonic}")
    bbl_bytes = build_bbl(tectonic, build_dir)
    print(f"Generated main.bbl ({len(bbl_bytes)} bytes)")

    full_tar = DIST_DIR / "cesaa_arxiv_submission.tar.gz"
    paper_tar = DIST_DIR / "cesaa_arxiv_paper_only.tar.gz"
    jcgt_zip = DIST_DIR / "cesaa_jcgt_supplement.zip"
    n_full, b_full = write_tarball(full_tar, bbl_bytes, include_anc=True)
    n_paper, b_paper = write_tarball(paper_tar, bbl_bytes, include_anc=False)
    n_zip, b_zip = write_jcgt_supplement_zip(jcgt_zip)
    print(f"Wrote {full_tar.name}: {n_full} files, {b_full/1048576:.2f} MiB raw, {full_tar.stat().st_size/1048576:.2f} MiB gz")
    print(f"Wrote {paper_tar.name}: {n_paper} files, {b_paper/1048576:.2f} MiB raw, {paper_tar.stat().st_size/1048576:.2f} MiB gz")
    print(f"Wrote {jcgt_zip.name}: {n_zip} files, {b_zip/1048576:.2f} MiB raw, {jcgt_zip.stat().st_size/1048576:.2f} MiB zip")

    if not args.skip_verify:
        verify_standalone_compile(tectonic, paper_tar, verify_dir)
        print("Standalone extract + tectonic compile of cesaa_arxiv_paper_only.tar.gz PASSED (0 errors, 0 undefined refs/cites).")
        verify_standalone_compile(tectonic, full_tar, verify_dir)
        print("Standalone extract + tectonic compile of cesaa_arxiv_submission.tar.gz PASSED (0 errors, 0 undefined refs/cites).")

    for d in (build_dir, verify_dir):
        if d.exists():
            shutil.rmtree(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
