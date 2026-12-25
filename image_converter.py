#!/usr/bin/env python3
"""Convert photos and pictures to AVIF or JPEG, with the same safeguards as mp4_converter.py.

Examples:
    # Try it first: shows what would happen, changes nothing
    python image_converter.py -f avif -i ~/Pictures --dry-run

    # Convert to AVIF, new files go to ./converted_images (originals untouched)
    python image_converter.py -f avif -i ~/Pictures

    # Convert in place: each original is replaced by its smaller AVIF
    python image_converter.py -f avif -r -i ~/Pictures

    # HEIC -> JPEG for compatibility, shrinking anything wider/taller than 2560 px
    python image_converter.py -f jpeg --max-size 2560 -r -i ~/Pictures/iPhone

Safeguards:
  - Files that change, move or disappear while being converted are left alone.
  - Files changed in the last 10 minutes are skipped (they may still be copying in).
  - Every result is re-opened and fully decoded, its size in pixels is checked,
    and a small preview is compared with the original's to catch broken output.
  - A result that isn't at least --min-saving percent smaller is thrown away and
    the original kept.
  - Photo info (EXIF: date taken, GPS, camera, orientation), colour profile and
    XMP are copied over, and the file keeps its original modified date.
  - The new file is written to a temporary name and only then renamed into place;
    the original is deleted only after the new file is complete and checked.
  - Animated images (GIF, animated WebP/AVIF, HEIC bursts) are skipped.
  - Files already in the target format are skipped, so runs can be repeated.

What is not carried over: iPhone depth maps (Portrait-mode refocus) and HDR
gain maps inside HEIC files. The photo itself is kept; those extra layers are not.
Live Photo videos (.mov) are separate files and are never touched.
"""
import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageChops, ImageOps, ImageStat

try:
    import pillow_heif
    pillow_heif.register_heif_opener()      # lets Pillow open .heic/.heif
    HEIF_OK = True
except ImportError:
    HEIF_OK = False

INPUT_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".bmp", ".avif"}
TARGET_EXT = {"avif": ".avif", "jpeg": ".jpg"}
TARGET_PIL = {"avif": "AVIF", "jpeg": "JPEG"}
DEFAULT_QUALITY = {"avif": 65, "jpeg": 85}
RECENT_FILE_SECS = 600      # skip files changed this recently: they may still be copying in
PREVIEW_DIFF_MAX = 12.0     # mean difference (0-255) allowed between 64x64 previews
TMP_PREFIX = ".imgconv_tmp_"

_lock = threading.Lock()
_stats = {"converted": 0, "skipped": 0, "kept": 0, "failed": 0, "before": 0, "after": 0}
_logfile = None


def log(msg):
    with _lock:
        print(msg, flush=True)
        if _logfile:
            _logfile.write(msg + "\n")
            _logfile.flush()


def count(key, before=0, after=0):
    with _lock:
        _stats[key] += 1
        _stats["before"] += before
        _stats["after"] += after


def fingerprint(path):
    """(size, mtime) of a file, or None if it's gone: tells us if it changed under us."""
    try:
        st = path.stat()
        return (st.st_size, st.st_mtime_ns)
    except FileNotFoundError:
        return None


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def is_target_format(path, fmt):
    """True if the file is already in the format we'd convert it to."""
    ext = path.suffix.lower()
    return (fmt == "avif" and ext == ".avif") or (fmt == "jpeg" and ext in (".jpg", ".jpeg"))


def preview(img):
    """Small grayscale thumbnail, upright, for comparing original and result."""
    return ImageOps.exif_transpose(img).convert("L").resize((64, 64), Image.Resampling.BILINEAR)


def find_images(inputs, output_dir):
    out_root = output_dir.resolve() if output_dir else None
    files = []
    for item in inputs:
        p = Path(item).expanduser()
        if p.is_file():
            if p.suffix.lower() in INPUT_EXTS:
                files.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if not f.is_file() or f.suffix.lower() not in INPUT_EXTS or f.name.startswith(TMP_PREFIX):
                    continue
                if out_root and out_root in f.resolve().parents:
                    continue          # never re-process our own output folder
                files.append(f)
        else:
            log(f"[Warn] Not found: {p}")
    return files


def convert_one(src, input_root, args):
    name = src.name
    if not src.exists():
        log(f"[Skip] {name}: no longer exists (moved or deleted since the run started).")
        return count("skipped")
    stamp = fingerprint(src)
    age = time.time() - stamp[1] / 1e9
    if age < RECENT_FILE_SECS:
        log(f"[Skip] {name}: changed {age / 60:.0f} min ago, may still be copying.")
        return count("skipped")
    if is_target_format(src, args.format) and not args.max_size:
        log(f"[Skip] {name}: already {args.format.upper()}.")
        return count("skipped")
    if src.suffix.lower() in (".heic", ".heif") and not HEIF_OK:
        log(f"[Skip] {name}: HEIC support (pillow-heif) is not installed.")
        return count("skipped")

    # Where the result goes
    new_name = src.stem + TARGET_EXT[args.format]
    if args.replace:
        dest = src.with_name(new_name)
        if dest.exists() and dest.resolve() != src.resolve():
            log(f"[Skip] {name}: a different file already has the name {new_name}.")
            return count("skipped")
    else:
        # Mirror the folder structure under the output folder, so same-named
        # pictures from different folders can't collide.
        parent = src.resolve().parent
        rel = parent.relative_to(input_root) if parent == input_root or input_root in parent.parents else Path()
        dest = args.output / rel / new_name
        if dest.exists():
            log(f"[Skip] {name}: already in the output folder.")
            return count("skipped")

    tmp = dest.with_name(f"{TMP_PREFIX}{os.getpid()}_{threading.get_ident()}_{new_name}")
    try:
        with Image.open(src) as img:
            if getattr(img, "n_frames", 1) > 1:
                log(f"[Skip] {name}: animated or multi-image file ({img.n_frames} frames).")
                return count("skipped")
            img.load()
            exif = img.info.get("exif") or (img.getexif().tobytes() if img.getexif() else None)
            icc = img.info.get("icc_profile")
            xmp = img.info.get("xmp")
            orig_preview = preview(img)
            work = img

            if args.max_size and max(work.size) > args.max_size:
                work = work.copy()
                work.thumbnail((args.max_size, args.max_size), Image.Resampling.LANCZOS)
            expected_size = work.size

            if args.format == "jpeg":
                if work.mode not in ("RGB", "L"):
                    # JPEG has no transparency: flatten onto white
                    rgba = work.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.getchannel("A"))
                    work = bg
            elif work.mode not in ("RGB", "RGBA", "L", "LA"):
                work = work.convert("RGBA" if "A" in work.getbands() else "RGB")

            if args.dry_run:
                log(f"[Dry run] {name} -> {dest}  ({work.size[0]}x{work.size[1]})")
                return count("skipped")

            save = {"quality": args.quality}
            if exif:
                save["exif"] = exif
            if icc:
                save["icc_profile"] = icc
            if xmp:
                save["xmp"] = xmp
            if args.format == "jpeg":
                save.update(optimize=True, progressive=True, subsampling="4:2:0")
            else:
                save.update(speed=args.speed)
            dest.parent.mkdir(parents=True, exist_ok=True)
            work.save(tmp, TARGET_PIL[args.format], **save)

        # --- Verify the result ---
        new_size, old_size = tmp.stat().st_size, stamp[0]
        if new_size == 0:
            raise RuntimeError("encoder wrote an empty file")
        with Image.open(tmp) as check:
            check.load()                      # full decode: catches truncated/corrupt output
            if check.size != expected_size:
                raise RuntimeError(f"size in pixels is {check.size}, expected {expected_size}")
            diff = ImageStat.Stat(ImageChops.difference(orig_preview, preview(check))).mean[0]
            if diff > PREVIEW_DIFF_MAX:
                raise RuntimeError(f"result looks different from the original (preview difference {diff:.1f})")
            if exif and not check.getexif():
                raise RuntimeError("photo info (EXIF) was lost")

        if new_size > old_size * (1 - args.min_saving / 100):
            tmp.unlink(missing_ok=True)
            log(f"[Keep] {name}: {human(old_size)} -> {human(new_size)} isn't at least "
                f"{args.min_saving:.0f}% smaller; original kept.")
            return count("kept")

        # The original must still be exactly what we read
        if fingerprint(src) != stamp:
            tmp.unlink(missing_ok=True)
            log(f"[Skip] {name}: moved, changed or deleted during conversion; result discarded.")
            return count("skipped")

        os.utime(tmp, ns=(stamp[1], stamp[1]))        # keep the original's date
        os.replace(tmp, dest)                          # atomic: dest is never half-written
        if args.replace and dest.resolve() != src.resolve():
            os.remove(src)
        saved = 100 * (1 - new_size / old_size)
        log(f"[Done] {name}: {human(old_size)} -> {human(new_size)} ({saved:.0f}% smaller)"
            f"{'' if args.replace else '  -> ' + str(dest)}")
        count("converted", old_size, new_size)
    except Exception as e:
        log(f"[Failed] {name}: {e}. Original untouched.")
        count("failed")
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def main():
    global _logfile
    ap = argparse.ArgumentParser(description="Convert pictures to AVIF or JPEG, safely.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("-i", "--input", nargs="+", required=True, help="files and/or folders (searched recursively)")
    ap.add_argument("-f", "--format", choices=("avif", "jpeg"), required=True, help="format to convert to")
    ap.add_argument("-q", "--quality", type=int, help="1-100 (default: avif 65, jpeg 85)")
    ap.add_argument("--max-size", type=int, metavar="PX",
                    help="shrink pictures whose longer side is bigger than this many pixels")
    ap.add_argument("-r", "--replace", action="store_true",
                    help="replace originals in place (default: write to the output folder)")
    ap.add_argument("-o", "--output", type=Path, default=Path("converted_images"),
                    help="output folder when not using -r (default: ./converted_images)")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="pictures converted at once (default: half the CPU threads)")
    ap.add_argument("--min-saving", type=float, default=10,
                    help="keep the original unless the result is at least this %% smaller (default 10)")
    ap.add_argument("--speed", type=int, default=6, help="AVIF encoder speed 0-10, lower = smaller but slower (default 6)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be done, change nothing")
    ap.add_argument("--log", type=Path, help="also write the log to this file")
    args = ap.parse_args()
    args.quality = args.quality or DEFAULT_QUALITY[args.format]
    if not 1 <= args.quality <= 100:
        ap.error("--quality must be 1-100")
    if args.log:
        _logfile = open(args.log, "a", encoding="utf-8")

    files = find_images(args.input, None if args.replace else args.output)
    mode = "REPLACE originals" if args.replace else f"write to {args.output}"
    log(f"Found {len(files)} pictures | format {args.format.upper()} quality {args.quality}"
        f"{f' | max {args.max_size}px' if args.max_size else ''} | {mode}{' | DRY RUN' if args.dry_run else ''}")
    if not HEIF_OK:
        log("[Warn] pillow-heif not installed: HEIC/HEIF files will be skipped.")

    roots = {}
    for item in args.input:
        p = Path(item).expanduser().resolve()
        root = p if p.is_dir() else p.parent
        roots[root] = root
    def root_of(f):
        fr = f.resolve()
        return max((r for r in roots if r == fr.parent or r in fr.parents), key=lambda r: len(r.parts), default=fr.parent)

    start = time.time()
    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda f: convert_one(f, root_of(f), args), files))
    except KeyboardInterrupt:
        log("\n[Stopped] Interrupted: pictures already finished are kept; the rest are untouched.")
    s = _stats
    took = time.time() - start
    log("-" * 60)
    log(f"Converted {s['converted']} | kept original (not smaller) {s['kept']} | "
        f"skipped {s['skipped']} | failed {s['failed']} | {took:.0f}s")
    if s["converted"]:
        log(f"Space: {human(s['before'])} -> {human(s['after'])} "
            f"(saved {human(s['before'] - s['after'])}, {100 * (1 - s['after'] / s['before']):.0f}%)")
    return 1 if s["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
