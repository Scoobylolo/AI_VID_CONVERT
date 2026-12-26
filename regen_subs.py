#!/usr/bin/env python3
"""Regenerate the AI subtitle tracks of already-converted videos with Cohere Transcribe 2.

Whisper missed about a fifth of the dialogue and its line timings were loose
(the earlier retime_subs.py post-fix made some lines worse). This rebuilds the
AI tracks from Cohere Transcribe 2, served by vLLM, using its word timings:

  - the spoken language, transcribed;
  - English, translated with opus-mt when the film isn't in English;
  - Spanish, translated from the file's own English subtitles when it has them
    (an existing track made that way is kept as it is), otherwise from the AI English.

    python regen_subs.py -i /media/blasha/ALL/Media/Movies --limit 3     # try a few
    python regen_subs.py -i /media/blasha/ALL/Media/Movies /media/blasha/ALL/Media/Shows ...

The vLLM server (Docker) is started if it isn't running and stopped at the end.
Only AI tracks change; video, audio, the file's own subtitles, chapters and tags
are copied as they are. Each video is copied to the SSD, rebuilt there, checked
(same video/audio tracks, same length, nothing shrunk, original unchanged
meanwhile) and copied back over the original, keeping its date. New tracks carry
AI_ENGINE=cohere-transcribe-2.0, so a rerun skips finished files.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mp4_converter as C  # noqa: E402  (language tables, speech-track choice, opus-mt translation)

import cohere_asr as ca  # noqa: E402  (Cohere server, transcription, line building)

FFMPEG = C.ENC_FFMPEG
ENGINE_TAG = ca.ENGINE_TAG
WORK_DIR = "/var/tmp"                      # SSD
RECENT_FILE_SECS = 600
KEEP_NOTE = "AI translated from English subs"
CJK, COHERE_LANGS = ca.CJK, ca.COHERE_LANGS

_lock = threading.Lock()
_gpu = threading.Lock()          # translation models share the GPU with vLLM: one at a time
_stats = {"done": 0, "skipped": 0, "failed": 0, "kept_old": 0}


def log(msg):
    with _lock:
        print(msg, flush=True)


def bump(key):
    with _lock:
        _stats[key] += 1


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


def write_srt(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for n, (a, b, t) in enumerate(lines, 1):
            f.write(f"{n}\n{C.format_timestamp(a)} --> {C.format_timestamp(b)}\n{t}\n\n")


def translate(lines, src, tgt):
    with _gpu:                         # translation models share the GPU: one at a time
        return ca.translate_sentences(lines, src, tgt, C.translate_lines)


# ---------- one video ----------

def is_ai(s):
    return s.get("codec_type") == "subtitle" and C.AI_TITLE_MARK in (s.get("tags", {}).get("title") or "")


def already_done(info):
    return any(is_ai(s) and {k.lower(): v for k, v in s.get("tags", {}).items()}.get("ai_engine") == ENGINE_TAG
               for s in info["streams"])


def process(path, args):
    name = path.name
    stamp = fingerprint(path)
    if stamp is None:
        return bump("skipped")
    if time.time() - stamp[1] / 1e9 < RECENT_FILE_SECS:
        log(f"[Skip] {name}: changed in the last 10 minutes.")
        return bump("skipped")
    info = probe(path)
    if not info:
        log(f"[Skip] {name}: could not read it.")
        return bump("skipped")
    if already_done(info) and not args.force:
        return bump("skipped")
    streams = info["streams"]
    k = C.speech_track(info)
    if k is None:
        return bump("skipped")
    duration = float(info["format"].get("duration") or 0)
    # The speech audio is cut to the video's own length: a broken audio track can claim to
    # run hours past the end of the film (Public Enemies: 5 h 34 of audio, 2 h 19 of video).
    vi = C.first_real_video_stream(info)
    speech_len = (C.video_duration(info, vi) if vi is not None else None) or duration
    if shutil.disk_usage(WORK_DIR).free < stamp[0] * 2.2 + 3e9:
        log(f"[Skip] {name}: not enough free space on the SSD.")
        return bump("skipped")

    with tempfile.TemporaryDirectory(prefix="regen_", dir=WORK_DIR) as td:
        td = Path(td)
        local = td / "src.mkv"
        shutil.copyfile(path, local)                         # one straight read of the library disk
        if fingerprint(path) != stamp:
            log(f"[Skip] {name}: changed while being copied.")
            return bump("skipped")
        wav = td / "speech.wav"
        if run([FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(local), "-map", f"0:a:{k}",
                "-t", f"{speech_len:.3f}", "-ac", "1", "-ar", "16000", str(wav)]).returncode != 0:
            log(f"[Failed] {name}: couldn't extract its audio.")
            return bump("failed")

        # 1. Language: the speech track's own language tag if it has one Cohere knows
        #    (detection can be fooled by chanting, babble or whispering); otherwise three
        #    one-minute samples transcribed in auto mode, majority vote.
        tag = C.tagged_language(info)
        lang = args.language or (tag if tag in COHERE_LANGS else ca.file_language(wav, speech_len, td, FFMPEG))
        old_ai = [s for s in streams if is_ai(s)]
        if lang is None:
            # too little speech in the samples: fall back to what the old AI track said
            tags = [C.normalize_tag(s.get("tags", {}).get("language")) for s in old_ai
                    if "transcribed" in (s.get("tags", {}).get("title") or "")]
            lang = next((code for code, (iso, _) in C.LANGUAGES.items() if tags and iso == tags[0]), None)
        if lang not in COHERE_LANGS:
            log(f"[Keep] {name}: language {lang or 'unknown'} isn't one Cohere supports; old AI subtitles kept.")
            return bump("kept_old")

        # 2. Full transcript with word timings, in that language.
        words = ca.asr(wav, lang).get("words", [])
        if len(words) < 5:
            log(f"[Keep] {name}: Cohere found almost no speech ({len(words)} words); old AI subtitles kept.")
            return bump("kept_old")
        try:
            source = ca.speaker_lines(words, ca.speaker_segments(wav), lang in CJK)
        except Exception as e:
            log(f"[Warning] {name}: speaker detection failed ({e}); lines made without speaker splits.")
            source = [(a, b, t, 0) for a, b, t in ca.build_lines(words, lang in CJK)]
        pairs = ca.dash_pairs(source, lang in CJK)

        # 3. The tracks
        human_en = next((s for s in streams if s.get("codec_type") == "subtitle" and not is_ai(s)
                         and C.normalize_tag(s.get("tags", {}).get("language")) == "eng"
                         and s.get("codec_name") in C.TEXT_SUB_CODECS
                         and not s.get("disposition", {}).get("forced")), None)
        keep = [s for s in old_ai if KEEP_NOTE in s.get("tags", {}).get("title", "")]
        new = [(lang, source, "AI transcribed")]
        english = source
        if lang != "en":
            english = translate(source, lang, "en") if (lang, "en") in C.TRANS_MODELS else []
            if english:
                new.append(("en", english, "AI translated"))
        if lang != "es" and not keep:
            if human_en is not None:
                sub_i = [s["index"] for s in streams if s.get("codec_type") == "subtitle"].index(human_en["index"])
                own = C.read_sub_track(local, sub_i, td)
                if own:
                    new.append(("es", translate(own, "en", "es"), KEEP_NOTE))
            if not any(code == "es" for code, _, _ in new) and english:
                new.append(("es", translate(english, "en", "es"), "AI translated"))
        remove = {s["index"] for s in old_ai if s not in keep}

        if args.dry_run:
            log(f"[Dry run] {name}: {lang}, {len(words)} words -> {len(source)} lines; would replace "
                f"{len(remove)} AI track(s) with {len(new)}" + (" (keeping the one from English subs)" if keep else ""))
            return bump("done")

        # 4. Rebuild on the SSD
        old_disp = {C.normalize_tag(s.get("tags", {}).get("language")): s.get("disposition", {}) for s in old_ai}
        cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(local)]
        for n, (code, lines, _) in enumerate(new):
            srt = td / f"new_{n}.srt"
            if lines and len(lines[0]) > 3:
                # quick two-speaker exchanges as "- a / - b", paired the same way in every track
                lines = ca.apply_dashes(lines, pairs if len(lines) == len(source) else [])
            write_srt(srt, lines)
            cmd += ["-i", str(srt)]
        maps = []
        for s in streams:
            if s["index"] not in remove:
                maps += ["-map", f"0:{s['index']}"]
        kept = len(streams) - len(remove)
        meta = []
        for n, (code, lines, note) in enumerate(new):
            maps += ["-map", f"{n + 1}:0"]
            iso, lname = C.lang_tag(code)
            o = kept + n
            disp = [d for d, v in old_disp.get(iso, {}).items() if v == 1 and d in ("default", "forced")]
            meta += [f"-metadata:s:{o}", f"language={iso}", f"-metadata:s:{o}", f"title={lname} ({note})",
                     f"-metadata:s:{o}", f"AI_ENGINE={ENGINE_TAG}", f"-disposition:{o}", "+".join(disp) or "0"]
        rebuilt = td / "out.mkv"
        cmd += maps + ["-map_metadata", "0", "-map_chapters", "0", "-c", "copy"] + meta + [str(rebuilt)]
        tmp = path.with_name(f".{path.stem}.regen_tmp.mkv")
        try:
            r = run(cmd)
            if r.returncode != 0:
                raise RuntimeError((r.stderr.strip().splitlines() or ["ffmpeg failed"])[-1])
            out = probe(rebuilt)
            if not out or len(out["streams"]) != kept + len(new):
                raise RuntimeError("unexpected number of tracks in the rebuilt file")
            count = lambda inf, t: sum(1 for s in inf["streams"] if s.get("codec_type") == t)
            for t in ("video", "audio", "attachment"):
                if count(out, t) != count(info, t):
                    raise RuntimeError(f"{t} track count changed")
            d1 = float(out["format"].get("duration") or 0)
            if abs(duration - d1) > 2:
                raise RuntimeError(f"length changed ({duration:.1f}s -> {d1:.1f}s)")
            if int(out["format"]["size"]) < int(info["format"]["size"]) * 0.97:
                raise RuntimeError("rebuilt file is unexpectedly smaller")
            shutil.copyfile(rebuilt, tmp)                     # one straight write back
            with open(tmp, "rb") as fh:
                os.fsync(fh.fileno())
            if tmp.stat().st_size != rebuilt.stat().st_size:
                raise RuntimeError("copy back to the library drive is incomplete")
            if fingerprint(path) != stamp:
                raise RuntimeError("the original changed while this was running")
            os.utime(tmp, ns=(stamp[1], stamp[1]))
            os.replace(tmp, path)
            log(f"[Done] {name}: {lang}, {len(source)} lines | replaced {len(remove)} AI track(s) with "
                f"{len(new)}: {', '.join(f'{c}' for c, _, _ in new)}" + (" (+kept Spanish from English subs)" if keep else ""))
            bump("done")
        except Exception as e:
            log(f"[Failed] {name}: {e}. Original untouched.")
            bump("failed")
        finally:
            tmp.unlink(missing_ok=True)


def safe_process(path, args):
    """process(), but an unexpected error fails only this video (it's retried next run)."""
    try:
        process(path, args)
    except Exception as e:
        log(f"[Failed] {path.name}: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}. Original untouched.")
        bump("failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", nargs="+", required=True, help="files or folders (searched recursively)")
    ap.add_argument("-j", "--jobs", type=int, default=3, help="videos worked on at once (default 3)")
    ap.add_argument("--limit", type=int, help="stop after this many videos (for testing)")
    ap.add_argument("--dry-run", action="store_true", help="transcribe and report, but change no files")
    ap.add_argument("--keep-server", action="store_true", help="leave the vLLM server running afterwards")
    ap.add_argument("--force", action="store_true", help="redo videos even if they were already regenerated")
    ap.add_argument("-l", "--language", choices=sorted(COHERE_LANGS),
                    help="the spoken language, when detection can't tell (e.g. a quiet film with mixed languages)")
    args = ap.parse_args()
    files = []
    for item in args.input:
        p = Path(item)
        files += [p] if p.is_file() else sorted(f for f in p.rglob("*.mkv") if not f.name.startswith("."))
    if args.limit:
        files = files[:args.limit]
    log(f"Regenerating AI subtitles for {len(files)} videos{' (dry run)' if args.dry_run else ''}...")
    started = ca.start_server(log)
    t = time.time()
    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda f: safe_process(f, args), files))
    finally:
        if started and not args.keep_server:
            ca.stop_server(log)
    s = _stats
    log("-" * 60)
    log(f"Done {s['done']} | old subtitles kept {s['kept_old']} | skipped {s['skipped']} | "
        f"failed {s['failed']} | {time.time() - t:.0f}s")
    return 1 if s["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
