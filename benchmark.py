"""Time a run of mp4_converter.py and print a table of where the time went.

Takes exactly the same arguments as mp4_converter.py, e.g.:

    python benchmark.py -i "/path/to/Season 01" -o /tmp/test_out
    python benchmark.py -i episode.mkv -o out --jobs 1 --crf 38

The converter runs unchanged; this only wraps its steps with timers and
samples CPU and GPU load every 2 seconds.
"""
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import mp4_converter as conv

T0 = time.time()
_lock = threading.Lock()
_ctx = threading.local()
steps = {}      # file label -> list of (step, start, end)
files = {}      # file label -> dict(source size/duration, output path, start, end)
samples = []    # (time, cpu %, gpu %)


def now():
    return time.time() - T0


def record(step, start, end, label=None):
    label = label or getattr(_ctx, "label", "-")
    with _lock:
        steps.setdefault(label, []).append((step, start, end))


def timed(name, step_name):
    """Replace conv.<name> with a version that records how long each call takes."""
    original = getattr(conv, name)

    def wrapper(*args, **kwargs):
        start = now()
        try:
            return original(*args, **kwargs)
        finally:
            record(step_name(*args, **kwargs), start, now())

    setattr(conv, name, wrapper)


timed("load_whisper", lambda *a, **k: "Load Whisper model")
timed("detect_language", lambda *a, **k: "Language detection")
timed("transcribe", lambda pipeline, audio, lang, task: f"Whisper {task} ({lang})")
timed("translate_lines", lambda lines, src, tgt: f"Translate {src}->{tgt}")


class _TimedSubprocess:
    """Stands in for the subprocess module inside the converter only."""

    def __getattr__(self, name):
        return getattr(subprocess, name)

    @staticmethod
    def run(cmd, *args, **kwargs):
        start = now()
        try:
            return subprocess.run(cmd, *args, **kwargs)
        finally:
            if cmd and cmd[0] == "ffmpeg":
                record("Extract audio for AI" if "pcm_s16le" in cmd else "Mux final MKV", start, now())


conv.subprocess = _TimedSubprocess()

_start_process = conv.start_process


def start_process(cmd):
    """Background encodes: a watcher thread records when each one really ends."""
    p = _start_process(cmd)
    step = "AV1 video encode (CPU)" if "libsvtav1" in cmd else "Opus audio encode (CPU)"
    label, start = _ctx.label, now()

    def watch():
        p.wait()
        record(step, start, now(), label)

    threading.Thread(target=watch, daemon=True).start()
    return p


conv.start_process = start_process

_move_into_place = conv.move_into_place


def move_into_place(src, dest):
    files[_ctx.label]["output"] = Path(dest)
    return _move_into_place(src, dest)


conv.move_into_place = move_into_place

_process = conv.process_video_parallel


def process_video_parallel(file_path, *args, **kwargs):
    # Files in different folders can share a short label (same SxxEyy);
    # give each its own so their steps and results aren't merged.
    base = conv.short_label(file_path)
    with _lock:
        label, n = base, 1
        while label in files:
            n += 1
            label = f"{base} #{n}"
        files[label] = {}
    _ctx.label = label
    files[label].update(
        source_size=file_path.stat().st_size,
        duration=conv.probe_duration(file_path),
        start=now(),
    )
    wall_start = time.time()
    try:
        return _process(file_path, *args, **kwargs)
    finally:
        info = files[_ctx.label]
        info["end"] = now()
        # With -r the result replaces the original as <name>.mkv instead of
        # going through move_into_place, so look for it there.
        out = info.get("output")
        if out is None:
            in_place = file_path.with_suffix(".mkv")
            if in_place.exists() and in_place.stat().st_mtime >= wall_start:
                out = info["output"] = in_place
        if out is not None and out.exists():
            info["output_size"] = out.stat().st_size
            info["output_duration"] = conv.probe_duration(out)


conv.process_video_parallel = process_video_parallel


def sampler():
    prev = None
    while True:
        with open("/proc/stat") as f:
            v = list(map(int, f.readline().split()[1:]))
        idle, total = v[3] + v[4], sum(v)
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            ).stdout
            gpu = float(out.split()[0])
        except Exception:
            gpu = None
        if prev and total > prev[1]:
            cpu = 100 * (1 - (idle - prev[0]) / (total - prev[1]))
            samples.append((now(), cpu, gpu))
        prev = (idle, total)
        time.sleep(2)


def fmt_time(seconds):
    if seconds is None:
        return "-"
    m, s = divmod(seconds, 60)
    return f"{int(m)}m {s:04.1f}s" if m else f"{s:.1f}s"


def fmt_mb(n):
    return f"{n / 1048576:,.0f} MB" if n else "-"


def table(headers, rows, align):
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]

    def line(cells):
        out = []
        for c, w, a in zip(cells, widths, align):
            out.append(str(c).rjust(w) if a == "r" else str(c).ljust(w))
        return "│ " + " │ ".join(out) + " │"

    bar = lambda l, m, r: l + m.join("─" * (w + 2) for w in widths) + r
    print(bar("┌", "┬", "┐"))
    print(line(headers))
    print(bar("├", "┼", "┤"))
    for r in rows:
        print(line(r))
    print(bar("└", "┴", "┘"))


def avg(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def report():
    total = now()
    print("\n" + "═" * 70)
    print(" BENCHMARK RESULTS")
    print("═" * 70)

    for label in [l for l in steps if l not in files]:
        for step, s, e in steps[label]:
            print(f" {step}: {fmt_time(e - s)}")

    for label, info in files.items():
        rows = []
        for step, s, e in sorted(steps.get(label, []), key=lambda x: x[1]):
            rows.append((step, fmt_time(s - info["start"]), fmt_time(e - info["start"]), fmt_time(e - s)))
        if not rows:
            continue
        print(f"\n {label}  (times from when this file started)")
        table(("Step", "Start", "End", "Took"), rows, "lrrr")

    rows = []
    for label, info in files.items():
        if "end" not in info or not steps.get(label):
            continue
        took = info["end"] - info["start"]
        out_size = info.get("output_size")
        out_dur = info.get("output_duration")
        change = f"{(out_size / info['source_size'] - 1) * 100:+.0f}%" if out_size else "-"
        diff = f"{out_dur - info['duration']:+.1f}s" if out_dur and info["duration"] else "-"
        speed = f"{info['duration'] / took:.1f}x" if info["duration"] else "-"
        rows.append((label, fmt_time(info["duration"]), fmt_time(out_dur), diff, fmt_time(took), speed,
                     fmt_mb(info["source_size"]), fmt_mb(out_size), change))
    if rows:
        print("\n Per file")
        table(("File", "Length before", "Length after", "Diff", "Took", "Speed",
               "Size before", "Size after", "Size"), rows, "lrrrrrrrr")

    video = sum(i["duration"] or 0 for l, i in files.items() if steps.get(l))
    cpu = avg(s[1] for s in samples)
    gpu = avg(s[2] for s in samples)
    rows = [
        ("Wall clock, whole run", fmt_time(total)),
        ("Video converted", fmt_time(video) if video else "-"),
        ("Overall speed", f"{video / total:.1f}x real time" if video else "-"),
        ("Average CPU load", f"{cpu:.0f}%" if cpu is not None else "-"),
        ("Average GPU load", f"{gpu:.0f}%" if gpu is not None else "-"),
    ]
    print("\n Overall")
    table(("Measure", "Value"), rows, "lr")


if __name__ == "__main__":
    threading.Thread(target=sampler, daemon=True).start()
    sys.argv = ["mp4_converter.py"] + sys.argv[1:]
    # Run the converter's own main block inside the wrapped module.
    source = Path(conv.__file__).read_text().split('if __name__ == "__main__":', 1)[1]
    try:
        exec(compile(textwrap.dedent(source), conv.__file__, "exec"), vars(conv))
    except SystemExit:
        pass
    finally:
        report()
