#!/usr/bin/env python3
"""Fix AI subtitle lines that stay on screen far too long, in already-converted videos.

Whisper often stretches a line's start back over the silence or music before
it (Monsters Inc's first line was on screen from 0:07 to 3:26), while its end
is right. This keeps each line's end and moves its start to just before it:
about 2 s plus reading time (15 characters a second). Only the subtitle tracks
this project made (titled "... (AI ...)") are touched; video, audio, other
subtitles, chapters and tags are copied as they are.

    python retime_subs.py -i /media/blasha/ALL/Media/Movies --dry-run   # report only
    python retime_subs.py -i /media/blasha/ALL/Media/Movies             # fix in place

Each video is copied to the SSD, fixed there and copied back, so the spinning
library disk only does one straight read and one straight write per file.

Safeguards: files changed in the last 10 minutes or while being fixed are left
alone; the fixed file is written next to the original under a temporary name,
checked (same tracks, same length, nothing dropped) and only then renamed over
it; the original's date is kept; files with nothing to fix aren't rewritten.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FFMPEG = "/home/blasha/AI_VID_CONVERT/tools/ffmpeg/bin/ffmpeg"
AI_TITLE_MARK = "(AI "
CHARS_PER_SEC = 15
BASE_SECS = 2.0
RECENT_FILE_SECS = 600
WORK_DIR = "/var/tmp"          # on the SSD
TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")

_lock = threading.Lock()
_stats = {"fixed_files": 0, "fixed_lines": 0, "clean": 0, "skipped": 0, "failed": 0}


def log(msg):
    with _lock:
        print(msg, flush=True)


def bump(key, n=1):
    with _lock:
        _stats[key] += n


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)


def probe(path):
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    return json.loads(r.stdout) if r.returncode == 0 and r.stdout else None


def fingerprint(path):
    try:
        st = path.stat()
        return (st.st_size, st.st_mtime_ns)
    except FileNotFoundError:
        return None


def to_sec(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000


def fmt(t):
    ms = round(max(0.0, t) * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_srt(text):
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        lines = block.split("\n")
        for i, line in enumerate(lines):
            m = TIME.search(line)
            if m:
                g = m.groups()
                cues.append([to_sec(*g[:4]), to_sec(*g[4:]), "\n".join(lines[i + 1:])])
                break
    return cues


def fix_cues(cues):
    """Shorten over-long lines from the front. Returns how many changed."""
    changed = 0
    prev_end = 0.0
    for c in cues:
        start, end, text = c
        longest = BASE_SECS + len(text.replace("\n", " ")) / CHARS_PER_SEC
        if end - start > longest:
            c[0] = max(end - longest, prev_end)
            changed += 1
        prev_end = max(prev_end, c[1])
    return changed


def write_srt(path, cues):
    with open(path, "w", encoding="utf-8") as f:
        for n, (a, b, t) in enumerate(cues, 1):
            f.write(f"{n}\n{fmt(a)} --> {fmt(b)}\n{t}\n\n")


def process(path, args):
    """Copy the video to the SSD, fix it there, copy the result back.

    The video library is on a spinning USB disk: this way it gets one straight
    read and (only if something changed) one straight write per file, instead of
    several reads and writes jumping around the disk at once.
    """
    name = path.name
    stamp = fingerprint(path)
    if stamp is None:
        return bump("skipped")
    if time.time() - stamp[1] / 1e9 < RECENT_FILE_SECS:
        log(f"[Skip] {name}: changed in the last 10 minutes.")
        return bump("skipped")
    info = probe(path)                       # reads only the file header
    if not info:
        log(f"[Skip] {name}: could not read it.")
        return bump("skipped")
    streams = info["streams"]
    ai = [s for s in streams if s.get("codec_type") == "subtitle" and s.get("codec_name") == "subrip"
          and AI_TITLE_MARK in s.get("tags", {}).get("title", "")]
    if not ai:
        return bump("clean")
    if shutil.disk_usage(WORK_DIR).free < stamp[0] * 2.2 + 2e9:
        log(f"[Skip] {name}: not enough free space on the SSD to work on it.")
        return bump("skipped")

    with tempfile.TemporaryDirectory(prefix="retime_", dir=WORK_DIR) as td:
        td = Path(td)
        local = td / "src.mkv"
        shutil.copyfile(path, local)                     # 1 straight read of the disk
        if fingerprint(path) != stamp:
            log(f"[Skip] {name}: changed while being copied.")
            return bump("skipped")

        # All AI tracks out in one pass over the (SSD) copy.
        cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(local)]
        for s in ai:
            cmd += ["-map", f"0:{s['index']}", "-c", "copy", str(td / f"s{s['index']}.srt")]
        if run(cmd).returncode != 0:
            log(f"[Failed] {name}: couldn't read its subtitle tracks.")
            return bump("failed")
        fixed, total = {}, 0
        for s in ai:
            cues = parse_srt((td / f"s{s['index']}.srt").read_text(encoding="utf-8", errors="replace"))
            n = fix_cues(cues)
            if n:
                out = td / f"f{s['index']}.srt"
                write_srt(out, cues)
                fixed[s["index"]] = out
                total += n
        if not fixed:
            return bump("clean")
        if args.dry_run:
            log(f"[Dry run] {name}: {total} lines would be fixed.")
            bump("fixed_lines", total)
            return bump("fixed_files")

        # Rebuild on the SSD: every stream in its original order, fixed AI tracks swapped in.
        rebuilt = td / "out.mkv"
        cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(local)]
        order = sorted(fixed)
        for idx in order:
            cmd += ["-i", str(fixed[idx])]
        maps, meta = [], []
        for out_i, s in enumerate(streams):
            if s["index"] in fixed:
                maps += ["-map", f"{order.index(s['index']) + 1}:0"]
                tags = s.get("tags", {})
                for key in ("language", "title"):
                    if key in tags:
                        meta += [f"-metadata:s:{out_i}", f"{key}={tags[key]}"]
                disp = [k for k, v in s.get("disposition", {}).items() if v == 1]
                meta += [f"-disposition:{out_i}", "+".join(disp) if disp else "0"]
            else:
                maps += ["-map", f"0:{s['index']}"]
        cmd += maps + ["-map_metadata", "0", "-map_chapters", "0", "-c", "copy"] + meta + [str(rebuilt)]
        tmp = path.with_name(f".{path.stem}.retime_tmp.mkv")
        try:
            r = run(cmd)
            if r.returncode != 0:
                raise RuntimeError(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "ffmpeg failed")
            # Check: same tracks, same length, nothing dropped
            new = probe(rebuilt)
            if not new or len(new["streams"]) != len(streams):
                raise RuntimeError("track count changed")
            for x, y in zip(streams, new["streams"]):
                if x.get("codec_type") != y.get("codec_type"):
                    raise RuntimeError("track order changed")
            d0, d1 = float(info["format"].get("duration", 0)), float(new["format"].get("duration", 0))
            if abs(d0 - d1) > 2:
                raise RuntimeError(f"length changed ({d0:.1f}s -> {d1:.1f}s)")
            s0, s1 = int(info["format"]["size"]), int(new["format"]["size"])
            if s1 < s0 * 0.98:
                raise RuntimeError(f"new file is unexpectedly smaller ({s0} -> {s1} bytes)")
            # Copy back (1 straight write), make sure it's all on disk, then swap it in.
            shutil.copyfile(rebuilt, tmp)
            with open(tmp, "rb") as fh:
                os.fsync(fh.fileno())
            if tmp.stat().st_size != rebuilt.stat().st_size:
                raise RuntimeError("copy back to the library drive is incomplete")
            if fingerprint(path) != stamp:
                raise RuntimeError("the original changed while fixing it")
            os.utime(tmp, ns=(stamp[1], stamp[1]))
            os.replace(tmp, path)
            log(f"[Fixed] {name}: {total} lines ({len(fixed)} track{'s' if len(fixed) > 1 else ''})")
            bump("fixed_lines", total)
            bump("fixed_files")
        except Exception as e:
            log(f"[Failed] {name}: {e}. Original untouched.")
            bump("failed")
        finally:
            tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", nargs="+", required=True, help="files or folders (searched recursively)")
    ap.add_argument("-j", "--jobs", type=int, default=2, help="files fixed at once (default 2: one copying in while another copies back)")
    ap.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    args = ap.parse_args()
    files = []
    for item in args.input:
        p = Path(item)
        files += [p] if p.is_file() else sorted(f for f in p.rglob("*.mkv") if not f.name.startswith("."))
    log(f"Checking {len(files)} videos{' (dry run)' if args.dry_run else ''}...")
    t = time.time()
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda f: process(f, args), files))
    s = _stats
    log("-" * 60)
    log(f"{'Would fix' if args.dry_run else 'Fixed'} {s['fixed_lines']} lines in {s['fixed_files']} videos | "
        f"already fine {s['clean']} | skipped {s['skipped']} | failed {s['failed']} | {time.time() - t:.0f}s")
    return 1 if s["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
