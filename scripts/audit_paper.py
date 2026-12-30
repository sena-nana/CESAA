#!/usr/bin/env python3
"""Automated pre-submission JCGT consistency & hygiene audit for paper/."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent.parent
MAIN_TEX = PAPER_DIR / "main.tex"
MAIN_PDF = PAPER_DIR / "main.pdf"
MAIN_LOG = PAPER_DIR / "main.log"
REFS_BIB = PAPER_DIR / "references.bib"
JCGT_DIR = PAPER_DIR / "jcgt"
JCGT_TEX = JCGT_DIR / "main_jcgt.tex"
JCGT_PDF = JCGT_DIR / "main_jcgt.pdf"
JCGT_LOG = JCGT_DIR / "main_jcgt.log"
ARXIV_TAR = PAPER_DIR / "dist" / "cesaa_arxiv_submission.tar.gz"
JCGT_ZIP = PAPER_DIR / "dist" / "cesaa_jcgt_supplement.zip"
SUPPLEMENT_DIR = PAPER_DIR / "supplement"
SUPPLEMENT_README = SUPPLEMENT_DIR / "README.md"


def strip_latex_for_wordcount(tex: str) -> str:
    text = re.sub(r"\\(textbf|textit|emph|texttt|textsc)\{([^}]*)\}", r"\2", tex)
    text = re.sub(r"\\(eq)?ref\{[^}]*\}", "X", text)
    text = re.sub(r"\\cite\{[^}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    text = text.replace("{", " ").replace("}", " ").replace("~", " ").replace("$", "")
    return text


def check_abstract_word_count(tex: str, errors: list[str]) -> tuple[int, int, int]:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
    if not m:
        errors.append("Missing \\begin{abstract}...\\end{abstract} block.")
        return 0, 0, 0
    raw = m.group(1).strip()
    raw_len = len(raw)
    cleaned = strip_latex_for_wordcount(raw)
    plain = re.sub(r"\s+", " ", cleaned).strip()
    plain_len = len(plain)
    words = [w for w in re.split(r"\s+", plain) if re.search(r"[A-Za-z0-9]", w)]
    if len(words) > 250:
        errors.append(f"Abstract word count {len(words)} exceeds 250-word limit.")
    if raw_len > 1800:
        errors.append(f"Abstract raw LaTeX length {raw_len} exceeds 1800-char limit (arXiv max 1920).")
    if plain_len > 1800:
        errors.append(f"Abstract plain-text length {plain_len} exceeds 1800-char limit (arXiv max 1920).")
    return len(words), raw_len, plain_len


def check_control_chars(tex: str, errors: list[str], label: str = "main.tex") -> None:
    """Catch literal ASCII control characters (e.g. TAB inside $1\\times$ -> '1imes')."""
    for match in re.finditer(r"[\x00-\x08\x09\x0b\x0c\x0e-\x1f]", tex):
        line = tex.count("\n", 0, match.start()) + 1
        start = max(0, match.start() - 20)
        end = min(len(tex), match.end() + 20)
        ctx = tex[start:end].replace("\n", "\\n")
        errors.append(
            f"Literal control character {match.group(0)!r} at {label}:{line}: {ctx!r}"
        )


def check_pure_ascii_and_placeholder(errors: list[str]) -> None:
    """Ensure TeX/Bib sources are pure ASCII (arXiv pdflatex-safe) with no draft author placeholder."""
    for path, label in [
        (MAIN_TEX, "main.tex"),
        (JCGT_TEX, "jcgt/main_jcgt.tex"),
        (REFS_BIB, "references.bib"),
    ]:
        if not path.exists():
            errors.append(f"Missing expected source file: {label}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, ch in enumerate(text):
            if ord(ch) > 127:
                line = text.count("\n", 0, i) + 1
                errors.append(f"Non-ASCII character {ch!r} (U+{ord(ch):04X}) at {label}:{line}.")
                break
        if path != REFS_BIB and re.search(r"\bReview manuscript\b", text, re.IGNORECASE):
            errors.append(f"Stale 'Review manuscript' author placeholder found in {label}.")
        if path == JCGT_TEX:
            check_control_chars(text, errors, label="jcgt/main_jcgt.tex")


def check_jcgt_and_arxiv_dist(errors: list[str], warnings: list[str], require_dist: bool) -> None:
    """Verify official JCGT build freshness/log and (when present or required) arXiv tarball hygiene."""
    if not JCGT_TEX.exists():
        errors.append("Missing paper/jcgt/main_jcgt.tex.")
    else:
        j_mtime = JCGT_TEX.stat().st_mtime
        if not JCGT_PDF.exists():
            errors.append("Missing paper/jcgt/main_jcgt.pdf.")
        elif JCGT_PDF.stat().st_mtime < j_mtime:
            errors.append("Stale paper/jcgt/main_jcgt.pdf (older than main_jcgt.tex).")
        if not JCGT_LOG.exists():
            errors.append("Missing paper/jcgt/main_jcgt.log.")
        elif JCGT_LOG.stat().st_mtime < j_mtime:
            errors.append("Stale paper/jcgt/main_jcgt.log (older than main_jcgt.tex).")
        else:
            log_txt = JCGT_LOG.read_text(encoding="utf-8", errors="replace")
            for line_no, line in enumerate(log_txt.splitlines(), 1):
                if line.startswith("! ") or "Undefined control sequence" in line:
                    errors.append(f"TeX error in jcgt/main_jcgt.log:{line_no}: {line}")
                if re.search(r"Reference .* undefined|Citation .* undefined|There were undefined", line):
                    errors.append(f"Undefined reference/citation in jcgt/main_jcgt.log:{line_no}: {line}")
                mh = re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", line)
                if mh and float(mh.group(1)) > 10.0:
                    errors.append(f"Overfull \\hbox ({float(mh.group(1)):.2f}pt) at jcgt/main_jcgt.log:{line_no}: {line}")
                mv = re.search(r"Overfull \\vbox \(([0-9.]+)pt too high\)", line)
                if mv and float(mv.group(1)) > 5.0:
                    errors.append(f"Overfull \\vbox ({mv.group(1)}pt) at jcgt/main_jcgt.log:{line_no}: {line}")
                if "Float too large for page" in line:
                    errors.append(f"Float overflow at jcgt/main_jcgt.log:{line_no}: {line}")

    if not ARXIV_TAR.exists():
        if require_dist:
            errors.append("Missing paper/dist/cesaa_arxiv_submission.tar.gz (run scripts/build_arxiv_bundle.py).")
        return
    banned_exts = {".pdf", ".log", ".aux", ".blg", ".out", ".exe", ".obj", ".pdb", ".gif", ".webp"}
    personal_re = re.compile(r"Users[\\/]+[^\\/]+[\\/]+|\.gemini[\\/]+antigravity|\bE:[\\/]", re.IGNORECASE)
    required = {
        "main.tex",
        "main.bbl",
        "references.bib",
        "figures/fig_teaser_portrait.png",
        "figures/fig_visual_main.png",
        "figures/fig_visual_appendix.png",
        "figures/fig_sparse_mask.png",
    }
    total_size = 0
    has_anc = False
    seen: set[str] = set()
    with tarfile.open(ARXIV_TAR, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = member.name.replace("\\", "/")
            seen.add(name)
            total_size += member.size
            if name.startswith("anc/"):
                has_anc = True
            p = Path(name)
            if p.suffix.lower() in banned_exts or "__pycache__" in p.parts:
                errors.append(f"Forbidden file inside arXiv bundle: {name}")
            if member.size > 10 * 1024 * 1024:
                errors.append(f"File exceeds 10 MiB arXiv ancillary guideline: {name} ({member.size} B)")
            if name in {"main.tex", "main.bbl", "references.bib"} or (
                name.startswith("anc/") and p.suffix.lower() in {".md", ".py", ".hlsl", ".h", ".cpp", ".bat", ".ps1", ".csv", ".json", ".txt"}
            ):
                fobj = tf.extractfile(member)
                if fobj is not None:
                    raw = fobj.read()
                    txt = raw.decode("utf-8", errors="replace")
                    if name in {"main.tex", "main.bbl", "references.bib"} and any(ord(c) > 127 for c in txt):
                        errors.append(f"Non-ASCII character inside arXiv bundle member {name}.")
                    if personal_re.search(txt):
                        errors.append(f"Personal/forbidden path inside arXiv bundle member {name}.")
    for req in sorted(required):
        if req not in seen:
            errors.append(f"Missing required member in arXiv bundle: {req}")
    if not has_anc:
        errors.append("arXiv bundle missing anc/ supplement directory.")
    if total_size > 50 * 1024 * 1024:
        errors.append(f"arXiv bundle uncompressed size {total_size/1048576:.2f} MiB exceeds 50 MiB limit.")

    if not JCGT_ZIP.exists():
        if require_dist:
            errors.append("Missing paper/dist/cesaa_jcgt_supplement.zip (run scripts/build_arxiv_bundle.py).")
    else:
        with zipfile.ZipFile(JCGT_ZIP, "r") as zf:
            znames = set(zf.namelist())
            for req in [
                "supplement/README.md",
                "supplement/LICENSE",
                "supplement/d3d12_demo/main.cpp",
                "supplement/d3d12_demo/build.bat",
                "supplement/results/d3d12_s5_s6_perf.csv",
                "supplement/video/m1_temporal_shimmer_30f.mp4",
            ]:
                if req not in znames:
                    errors.append(f"Missing required member in JCGT supplement zip: {req}")
            for zn in znames:
                zp = Path(zn)
                if zp.suffix.lower() in banned_exts or "__pycache__" in zp.parts:
                    errors.append(f"Forbidden file inside JCGT supplement zip: {zn}")


def check_banned_patterns(tex: str, errors: list[str]) -> None:
    banned = [
        (r"\bthe old\b", "Draft phrase 'the old'"),
        (r"0\.336|0\.958|6\.012|6\.28\\times|0\.099", "Stale v12 portrait/overlay timing"),
        (r"recheck harness", "Stale mixed-harness caveat"),
        (r"unoptimized multi-rig", "Stale unoptimized SSAA caveat"),
        (r"S4-Adv\s*\(Screen\+Mult\)", "Contradictory 'S4-Adv (Screen+Mult)' label"),
        (r"1\.06 vs\.\s*2\.47", "Contradictory Table 9 prose"),
        (r"\.webp\b|\.gif\b", "Legacy .webp/.gif video reference"),
        (r"verified cleanly on .*\\textbf\{S1\}[^-]", "Outdated Python S1-only claim"),
        (r"0\.00\$?--\$?0\.14", "Inaccurate 0.00-0.14 dB D3D12-Vulkan range"),
    ]
    for pattern, label in banned:
        for match in re.finditer(pattern, tex, re.IGNORECASE):
            line = tex.count("\n", 0, match.start()) + 1
            errors.append(f"Banned pattern ({label}) matched at main.tex:{line}: {match.group(0)!r}")


def check_dangling_dataset_acronyms(tex: str, errors: list[str]) -> None:
    """Fail if H3, Mark, M7, or TRANSFER.md appear without definition in Sec 4.1 or App A."""
    sec_setup = ""
    m_setup = re.search(r"\\label\{sec:setup\}(.*?)(?:\\subsection|\\section)", tex, re.DOTALL)
    if m_setup:
        sec_setup = m_setup.group(1)
    app_bench = ""
    m_app = re.search(r"\\label\{app:benchmarks\}(.*?)(?:\\section|\\end\{document\})", tex, re.DOTALL)
    if m_app:
        app_bench = m_app.group(1)
    defined_zone = sec_setup + "\n" + app_bench

    checks = [
        (r"\bH3\b", "H3"),
        (r"\bMark\b", "Mark"),
        (r"\bM7\b", "M7"),
    ]
    for pattern, label in checks:
        if re.search(pattern, defined_zone):
            continue
        for match in re.finditer(pattern, tex):
            line = tex.count("\n", 0, match.start()) + 1
            errors.append(
                f"Dangling undefined identifier '{label}' at main.tex:{line} "
                f"(not defined in Section 4.1 or Appendix A)."
            )
    if not re.search(r"TRANSFER\.md", defined_zone):
        for match in re.finditer(r"TRANSFER\.md", tex):
            prefix = tex[max(0, match.start() - 60):match.start()]
            # Allow explicit relative path (with LaTeX-escaped underscores / \allowbreak)
            norm_prefix = prefix.replace(r"\_", "_").replace(r"\allowbreak", "")
            if norm_prefix.endswith("experiments/moment_phase/"):
                transfer_path = SUPPLEMENT_DIR / "experiments/moment_phase/TRANSFER.md"
                if not transfer_path.exists():
                    errors.append("Referenced supplement/experiments/moment_phase/TRANSFER.md does not exist.")
            else:
                line = tex.count("\n", 0, match.start()) + 1
                errors.append(
                    f"Dangling bare 'TRANSFER.md' at main.tex:{line} "
                    f"(use full path supplement/experiments/moment_phase/TRANSFER.md or define in Section 4.1 / Appendix A)."
                )


def check_s1_sparse_consistency(tex: str, errors: list[str]) -> None:
    """Check that all reported S1 sparse pixel percentages match across main.tex."""
    findings: list[tuple[str, str]] = []

    m_setup = re.search(
        r"\\textbf\{S1 \(Radial Lineart\)\.\}[^\n]*?(\d+\.\d+)\\%\$?\s*sparse",
        tex,
    )
    if m_setup:
        findings.append(("Section 4.1 S1 bullet", m_setup.group(1)))

    m_t3 = re.search(
        r"\\textbf\{S1\}[^\n]*?(\d+\.\d+)\\%\s*sp\.",
        tex,
    )
    if m_t3:
        findings.append(("Table 3 S1 row", m_t3.group(1)))

    for match in re.finditer(r"(\d+\.\d+)\\%\$?\s*sparse(?:\s+(?:px|coverage))?", tex):
        line_no = tex.count("\n", 0, match.start()) + 1
        ctx_start = max(0, match.start() - 420)
        ctx = tex[ctx_start:match.start()]
        # Only attribute to S1 when S1 appears more recently than S2-S6/M1
        last_s1 = max(ctx.rfind(r"\textbf{S1}"), ctx.rfind(r"\textbf{S1 "))
        last_other = max(
            ctx.rfind(tag)
            for tag in [
                r"\textbf{S2", r"\textbf{S3", r"\textbf{S4", r"\textbf{S5", r"\textbf{S6", r"\textbf{M1",
                "S2:", "S3:", "S4:", "S5:", "S6:", "M1-",
            ]
        )
        if last_s1 > last_other and last_s1 != -1 and match.group(1).startswith("5."):
            findings.append((f"main.tex:{line_no} inline S1", match.group(1)))

    m_app = re.search(
        r"\\paragraph\*\{S1:\s*Radial Lineart\.\}\s*[^\n]*?(\d+\.\d+)\\%\$?\s*sparse",
        tex,
    )
    if m_app:
        findings.append(("Appendix A S1 paragraph", m_app.group(1)))

    values = {val for _, val in findings}
    if len(findings) < 2:
        errors.append(f"Could not locate enough S1 sparse percentage mentions to cross-check (found {findings}).")
    elif len(values) > 1:
        detail = ", ".join(f"{loc}={val}%" for loc, val in findings)
        errors.append(f"Inconsistent S1 sparse percentage across main.tex: {detail}.")


def check_contracts_and_alg1(tex: str, errors: list[str]) -> None:
    m = re.search(r"\\begin\{algorithm\}.*?\\label\{alg:ewa\}.*?\\end\{algorithm\}", tex, re.DOTALL)
    if not m:
        errors.append("Missing Algorithm 1 (alg:ewa).")
    else:
        alg = m.group(0)
        for required_tok in [r"r_{\text{eff}}", r"g(f)", r"\sigma_{1\text{D}}", r"\operatorname{SafeBounds}"]:
            if required_tok not in alg:
                errors.append(f"Algorithm 1 missing explicit definition/use of {required_tok}.")
        if r"\operatorname{SafeBounds}(\mathbf{u}, \mathcal{B}, 0)" not in alg:
            errors.append("Algorithm 1 Line 3 fast path must use SafeBounds(u, B, 0).")
        if alg.count(r"\operatorname{SafeBounds}(\mathbf{u}, \mathcal{B}, \ell_{\text{eff}})") < 3:
            errors.append("Algorithm 1 must use SafeBounds(u, B, l_eff) across trilinear and EWA paths.")
        body_match = re.search(r"\\begin\{algorithmic\}.*?\\end\{algorithmic\}", alg, re.DOTALL)
        if body_match:
            steps_only = re.sub(r"\\Require[^\n]*\n", "", body_match.group(0), count=1)
            first_assign = steps_only.find(r"\ell_{\text{eff}} \gets")
            first_use = steps_only.find(r"\ell_{\text{eff}}")
            if first_assign == -1 or (first_use != -1 and first_use < first_assign):
                errors.append("Algorithm 1 references l_eff before it is assigned.")

    for req, desc in [
        ("exact partition of the fragment domain", "Section 3.3 exhaustive partition"),
        ("vkGetPhysicalDeviceFormatProperties", "Vulkan VK_FORMAT_S8_UINT feature check"),
        (r"(?:App\.|Appendix)~\\ref\{app:benchmarks\}", "Forward pointer to Appendix A on S3-Stripe"),
        (r"\\label\{app:full_tables\}", "Appendix C complete benchmark tables section"),
        (r"\\label\{tab:perf_summary\}", "Main-body compact Table 5 performance summary"),
        (r"\\label\{fig:quality_pareto\}", "Figure 5 quality vs 4K Pareto + FLIP chart"),
        (r"\\label\{fig:ablation_summary\}", "Figure 6 ablation summary chart"),
        (r"\\label\{fig:d3d12_perf\}", "Figure 8 public D3D12 wall-clock & D24S8 VRAM chart"),
    ]:
        if not re.search(req, tex):
            errors.append(f"Missing required specification check: {desc}")


def check_tables_and_fig5(tex: str, errors: list[str], canonical_json: Path | None) -> None:
    t3 = re.search(r"\\label\{tab:quality\}.*?\\label\{tab:quality_cont\}.*?\\end\{table\*\}", tex, re.DOTALL)
    if not t3:
        t3 = re.search(r"\\label\{tab:quality\}.*?\\end\{table\*\}", tex, re.DOTALL)
    if not t3:
        errors.append("Missing Table 3 (tab:quality).")
    else:
        t3_txt = t3.group(0)
        for tok in [
            "S6", "43.95", "43.09", "44.89", "45.00",
            r"\Delta\text{LOD}{=}{-}0.5", "45.38", "48.62", "41.82",
            "FLIP-W", "3.77", "3.59", "2.51",
        ]:
            if tok not in t3_txt:
                errors.append(f"Table 3 missing expected v14 token: {tok}")

    if "Andersson2020FLIP" not in tex:
        errors.append("Missing Andersson2020FLIP citation in main.tex.")

    t4 = re.search(r"\\label\{tab:ablation_temporal\}.*?\\end\{table\}", tex, re.DOTALL)
    if not t4:
        errors.append("Missing Table 4 (tab:ablation_temporal).")
    else:
        t4_txt = t4.group(0)
        for tok in ["S6 Kernel", "7.606", "7.594", "4.815", "48.67", "48.49", "37.75"]:
            if tok not in t4_txt:
                errors.append(f"Table 4 missing expected v14 token: {tok}")

    t5 = re.search(r"\\label\{tab:continuity\}.*?\\end\{table\}", tex, re.DOTALL)
    if not t5 or "19.51" not in t5.group(0):
        errors.append("Table 5 missing S6 continuity row (19.51).")

    t6 = re.search(r"\\label\{tab:local_ablation\}.*?\\end\{table\}", tex, re.DOTALL)
    if not t6:
        errors.append("Missing Table 6 (tab:local_ablation).")
    else:
        t6_txt = t6.group(0)
        for tok in [r"EWA Calibration", r"Ring $L_1$", "1.40", "2.31", "45.376", "45.384", "45.372", "43.946", "43.953", "43.957"]:
            if tok not in t6_txt:
                errors.append(f"Table 6 missing calibration or genuine sigma_r value: {tok}")

    t7 = re.search(r"\\label\{tab:perf\}.*?\\end\{table\*\}", tex, re.DOTALL)
    if not t7:
        errors.append("Missing Table 7 (tab:perf).")
    else:
        t7_txt = t7.group(0)
        if len(re.findall(r"\\multirow\{15\}\{", t7_txt)) != 4 or len(re.findall(r"\\multirow\{14\}\{", t7_txt)) != 1:
            errors.append("Table 7 must have 4 Portrait blocks (15 rows) and 1 Overlay block (14 rows).")
        if r"^\S" in t7_txt:
            errors.append("Table 7 still contains mixed-harness ^\\S marker.")
        for line in t7_txt.splitlines():
            if "&" in line and r"\\" in line and "SSAA" in line and "& --- &" in line:
                if line.count("& --- &") >= 3:
                    errors.append(f"Table 7 SSAA row still has missing CPU Rec: {line.strip()}")

    f5 = None
    for m in re.finditer(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", tex, re.DOTALL):
        if r"\label{fig:perf_scaling}" in m.group(0):
            f5 = m
            break
    if not f5:
        errors.append("Missing Figure 5 (fig:perf_scaling).")
    else:
        f5_txt = f5.group(0)
        for expected in [
            "(1,0.156) (2,0.419) (3,0.552) (4,0.977)",
            "(1,0.731) (2,1.428) (3,2.516) (4,5.654)",
            "5.79\\times",
        ]:
            if expected not in f5_txt:
                errors.append(f"Figure 5 missing synced v13 value: {expected}")
        if not re.search(r"xmax\s*=\s*\d+(?:\.\d+)?", f5_txt):
            errors.append("Figure 5 missing explicit xmax setting.")

    t8 = re.search(r"\\label\{tab:sparsity_curve\}.*?\\end\{table\}", tex, re.DOTALL)
    if not t8 or "0.422" not in t8.group(0) or "2.486" not in t8.group(0):
        errors.append("Table 8 missing synced v13 sparsity_curve values (0.422 / 2.486).")

    t9 = re.search(r"\\label\{tab:rov_sync\}.*?\\end\{table\*\}", tex, re.DOTALL)
    if not t9 or "0.549" not in t9.group(0) or "0.938" not in t9.group(0) or "0.307" not in t9.group(0):
        errors.append("Table 9 missing synced v13 rov_timings values (0.549 / 0.938 / 0.307).")

    if canonical_json is not None and t7:
        if not canonical_json.exists():
            errors.append(f"Canonical JSON not found: {canonical_json}")
        else:
            data = json.loads(canonical_json.read_text(encoding="utf-8"))
            pt = {(tuple(e["res"]), e["method"]): e for e in data["portrait_timings"]}
            ov = {e["method"]: e for e in data["overlay_timings"]}
            t7_txt = t7.group(0)
            for res in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]:
                for mname in ["CESAA (Ours)", "2x2 SSAA (4-spp)", "4x4 SSAA (16-spp)", "4x MSAA (Cropped PS, dLOD=-1, 16x)"]:
                    e = pt[(res, mname)]
                    pat = rf"(?:\\textbf\{{)?{e['gpu_ms']:.3f}\}}?\s*&.*&\s*{e['cpu_rec_ms']:.2f}\s*&"
                    if not re.search(pat, t7_txt):
                        errors.append(f"Table 7 mismatch for {res} {mname}: expected gpu={e['gpu_ms']:.3f}, cpu={e['cpu_rec_ms']:.2f}")
            for mname in ["CESAA Cropped (Ours)", "2x2 SSAA (4-spp)", "4x4 SSAA (16-spp)"]:
                e = ov[mname]
                pat = rf"(?:\\textbf\{{)?{e['gpu_ms']:.3f}\}}?\s*&.*&\s*{e['cpu_rec_ms']:.2f}\s*&"
                if not re.search(pat, t7_txt):
                    errors.append(f"Table 7 Overlay mismatch for {mname}: expected gpu={e['gpu_ms']:.3f}, cpu={e['cpu_rec_ms']:.2f}")


def check_supplement_readme(errors: list[str]) -> None:
    if not SUPPLEMENT_README.exists():
        errors.append("Missing supplement/README.md.")
        return
    txt = SUPPLEMENT_README.read_text(encoding="utf-8")
    banned = [
        (r"unbiased\s+Level-0", "Stale 'unbiased Level-0' reference claim"),
        (r"unbiased\s+reference", "Stale 'unbiased reference' claim"),
        (r"unbiased\s+ground\s+truth", "Stale 'unbiased ground truth' claim"),
        (r"reproduces\s+CESAA's\s+win\s+over\s+per-sample\s+MSAA\s+in\s+`?S6`?", "Stale S6 win claim contradicting D3D12 results"),
    ]
    for pattern, label in banned:
        for match in re.finditer(pattern, txt, re.IGNORECASE):
            # Allow explicit negations such as "not an unbiased ground truth"
            prefix = txt[max(0, match.start() - 16):match.start()].lower()
            if "not " in prefix or "not an " in prefix or "no " in prefix:
                continue
            line = txt.count("\n", 0, match.start()) + 1
            errors.append(f"Banned stale claim in supplement/README.md:{line} ({label}): {match.group(0)!r}")


def check_supplement(errors: list[str], run_supplement: bool) -> None:
    required_files = [
        "README.md",
        "shaders/ewa_sampling.hlsl",
        "shaders/conflict_mrt.hlsl",
        "shaders/stencil_classify.hlsl",
        "shaders/triangular_mask.hlsl",
        "shaders/sparse_resolve.hlsl",
        "d3d12_demo/main.cpp",
        "d3d12_demo/scenes_s2_s5.h",
        "d3d12_demo/build.bat",
        "demo/cesaa_reference_demo.py",
        "scripts/generate_s1_s4_scenes.py",
        "scripts/quality_study.py",
        "scripts/moment_study.py",
        "results/selection.csv",
        "results/seams.csv",
        "results/linear.csv",
        "results/moments.csv",
        "results/convergence.csv",
        "results/d3d12_s5_s6_perf.csv",
        "video/m1_temporal_shimmer_30f.mp4",
    ]
    for rel in required_files:
        if not (SUPPLEMENT_DIR / rel).exists():
            errors.append(f"Missing referenced supplement file: supplement/{rel}")
    for stray in SUPPLEMENT_DIR.rglob("*"):
        if stray.name == "__pycache__" or stray.suffix.lower() in {".exe", ".obj", ".pdb", ".gif", ".webp"}:
            errors.append(f"Stray build/legacy artifact in supplement: {stray.relative_to(PAPER_DIR)}")

    mp4_path = SUPPLEMENT_DIR / "video/m1_temporal_shimmer_30f.mp4"
    if mp4_path.exists():
        hdr = mp4_path.read_bytes()[:4096]
        if b"ftyp" not in hdr or b"avc1" not in mp4_path.read_bytes():
            errors.append("video/m1_temporal_shimmer_30f.mp4 missing valid H.264/avc1 MP4 container atoms.")

    if run_supplement:
        with tempfile.TemporaryDirectory(prefix="cesaa_audit_py_") as tmpdir:
            proc = subprocess.run(
                [sys.executable, "-B", str(SUPPLEMENT_DIR / "demo/cesaa_reference_demo.py"), "--scenes", "all", "--width", "320", "--out-dir", tmpdir],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                errors.append(f"Python supplement failed (exit {proc.returncode}): {proc.stderr or proc.stdout}")
            else:
                out_all = proc.stdout + "\n" + proc.stderr
                for s in [
                    "s1_radial_lineart",
                    "s2_aniso_warp",
                    "s3_layered_overlap",
                    "s4_mask_and_blend",
                    "s5_clockwork_botanical",
                    "s6_minified_cel_emblem",
                ]:
                    if s not in out_all:
                        errors.append(f"Python supplement output missing scene {s}.")


def check_build_freshness_and_log(errors: list[str], warnings: list[str]) -> None:
    tex_mtime = MAIN_TEX.stat().st_mtime
    if not MAIN_PDF.exists():
        errors.append("Missing paper/main.pdf (run tectonic --keep-logs main.tex first).")
    elif MAIN_PDF.stat().st_mtime < tex_mtime:
        errors.append(
            f"Stale paper/main.pdf (mtime {MAIN_PDF.stat().st_mtime:.0f} < main.tex mtime {tex_mtime:.0f}). "
            "Recompile with tectonic --keep-logs main.tex."
        )

    if not MAIN_LOG.exists():
        errors.append("Missing paper/main.log (run tectonic --keep-logs main.tex first).")
        return
    if MAIN_LOG.stat().st_mtime < tex_mtime:
        errors.append(
            f"Stale paper/main.log (mtime {MAIN_LOG.stat().st_mtime:.0f} < main.tex mtime {tex_mtime:.0f}). "
            "Recompile with tectonic --keep-logs main.tex."
        )

    log_txt = MAIN_LOG.read_text(encoding="utf-8", errors="replace")
    for line_no, line in enumerate(log_txt.splitlines(), 1):
        if line.startswith("! ") or "Undefined control sequence" in line:
            errors.append(f"TeX error in main.log:{line_no}: {line}")
        if re.search(r"Reference .* undefined|Citation .* undefined|There were undefined", line):
            errors.append(f"Undefined reference/citation in main.log:{line_no}: {line}")
        m = re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", line)
        if m:
            pts = float(m.group(1))
            if pts > 10.0:
                warnings.append(f"Overfull \\hbox ({pts:.2f}pt) at main.log:{line_no}: {line}")
        mv = re.search(r"Overfull \\vbox \(([0-9.]+)pt too high\)", line)
        if mv and float(mv.group(1)) > 5.0:
            errors.append(f"Overfull \\vbox ({mv.group(1)}pt) at main.log:{line_no}: {line}")
        if "Float too large for page" in line:
            errors.append(f"Float overflow at main.log:{line_no}: {line}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-supplement", action="store_true", help="Execute Python reference demo across S1-S6")
    parser.add_argument(
        "--canonical-json",
        type=Path,
        default=Path(os.environ["CESAA_CANONICAL_JSON"]) if os.environ.get("CESAA_CANONICAL_JSON") else None,
        help="Optional path to canonical RTX 5060 benchmark JSON (or set CESAA_CANONICAL_JSON env var)",
    )
    parser.add_argument(
        "--require-dist",
        action="store_true",
        help="Fail if dist/cesaa_arxiv_submission.tar.gz is missing (otherwise validate only when present).",
    )
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    tex = MAIN_TEX.read_text(encoding="utf-8")
    wc, raw_len, plain_len = check_abstract_word_count(tex, errors)
    check_control_chars(tex, errors)
    check_pure_ascii_and_placeholder(errors)
    check_banned_patterns(tex, errors)
    if re.search(r"anc/|ancillary|JCGT supplemental archive", tex, re.IGNORECASE):
        errors.append("main.tex still references anc/, ancillary files, or 'JCGT supplemental archive'.")
    if JCGT_TEX.exists():
        jtxt = JCGT_TEX.read_text(encoding="utf-8", errors="replace")
        if re.search(r"anc/|arXiv ancillary", jtxt, re.IGNORECASE):
            errors.append("jcgt/main_jcgt.tex still references anc/ or 'arXiv ancillary'.")
    check_dangling_dataset_acronyms(tex, errors)
    check_s1_sparse_consistency(tex, errors)
    check_contracts_and_alg1(tex, errors)
    check_tables_and_fig5(tex, errors, args.canonical_json)
    check_supplement_readme(errors)
    check_supplement(errors, args.run_supplement)
    check_build_freshness_and_log(errors, warnings)
    check_jcgt_and_arxiv_dist(errors, warnings, args.require_dist)

    study = SUPPLEMENT_DIR / "results/convergence.csv"
    if study.exists():
        with study.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        refs = {"ref_64", "ref_256", "ref_1024", "jitter_17", "jitter_29", "jitter_43", "jitter_71"}
        expected = {(f"S{i}", ref) for i in range(1, 7) for ref in refs} | {("S6", "ref_4096")}
        if len(rows) != len(expected) or {(r["scene"], r["reference"]) for r in rows} != expected:
            errors.append("Incomplete D3D12 reference sweep.")
        for row in rows:
            full = max(float(row[k]) for k in ("aniso8", "aniso16", "aniso0", "ewa0", "ewa1"))
            delta = float(row["cesaa"]) - full
            if not abs(delta - float(row["delta"])) < 2e-7:
                errors.append(f"Check reported full-sample margin for {row['scene']} {row['reference']}")
        if len(rows) == len(expected) and {(r["scene"], r["reference"]) for r in rows} == expected:
            table = tex.split(r"\label{tab:study}")[-1].split(r"\end{table}")[0]
            for i in range(1, 7):
                scene = f"S{i}"
                values = {r["reference"]: r for r in rows if r["scene"] == scene}
                jitter = [float(r["delta"]) for k, r in values.items() if k.startswith("jitter")]
                ref = values["ref_1024"]
                projected = [float(values[f"ref_{n}"]["delta"]) for n in (64, 256, 1024)]
                projected += [min(jitter), max(jitter), float(ref["cesaa"]), float(ref[ref["best"]])]
                line = next((line for line in table.splitlines() if line.startswith(scene + " &")), "")
                if re.findall(r"-?\d+\.\d+", line) != [f"{v:.2f}" for v in projected]:
                    errors.append(f"D3D12 reference table disagrees with CSV for {scene}.")
    if "unbiased ground truth" in tex.lower() or "0.10559" not in tex:
        errors.append("Check reference terminology and remapped LOD bound.")

    print(f"Abstract: {wc} / 250 words, {raw_len} raw chars, {plain_len} plain chars (limit 1800)")
    if args.canonical_json is None:
        print("Note: --canonical-json not supplied; skipped optional Table 7 JSON cross-check.")
    if warnings:
        print(f"Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"  WARN: {w}")
    if errors:
        print(f"FAILED with {len(errors)} error(s):")
        for e in errors:
            print(f"  FAIL: {e}")
        return 1
    print("ALL JCGT PAPER AUDIT GATES PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
