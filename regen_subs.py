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

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mp4_converter as C  # noqa: E402  (language tables, speech-track choice, opus-mt translation)

FFMPEG = C.ENC_FFMPEG
URL = "http://127.0.0.1:8011/v1/audio/transcriptions"
CONTAINER = "cohere-asr"
IMAGE = "vllm/vllm-openai:cohere-asr-v2"
ENGINE_TAG = "cohere-transcribe-2.0"
WORK_DIR = "/var/tmp"                      # SSD
RECENT_FILE_SECS = 600
KEEP_NOTE = "AI translated from English subs"
CJK = {"ja", "zh"}
COHERE_LANGS = {"en", "es", "fr", "it", "pt", "de", "nl", "pl", "el", "ja", "zh", "ko", "vi", "ar"}

# opus-mt models for translating into English (en<->es are in mp4_converter already)
C.TRANS_MODELS.update({
    ("ja", "en"): "Helsinki-NLP/opus-mt-ja-en", ("it", "en"): "Helsinki-NLP/opus-mt-it-en",
    ("de", "en"): "Helsinki-NLP/opus-mt-de-en", ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
    ("ko", "en"): "Helsinki-NLP/opus-mt-ko-en", ("zh", "en"): "Helsinki-NLP/opus-mt-zh-en",
    ("nl", "en"): "Helsinki-NLP/opus-mt-nl-en", ("pl", "en"): "Helsinki-NLP/opus-mt-pl-en",
    ("vi", "en"): "Helsinki-NLP/opus-mt-vi-en", ("ar", "en"): "Helsinki-NLP/opus-mt-ar-en",
    ("pt", "en"): "Helsinki-NLP/opus-mt-ROMANCE-en", ("el", "en"): "Helsinki-NLP/opus-mt-grk-en",
})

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


# ---------- vLLM server ----------

def server_up():
    try:
        return requests.get("http://127.0.0.1:8011/v1/models", timeout=3).ok
    except requests.RequestException:
        return False


def start_server():
    if server_up():
        return False
    run(["docker", "rm", "-f", CONTAINER])
    cmd = ["docker", "run", "-d", "--name", CONTAINER, "--gpus", "all", "--ipc", "host",
           "-p", "127.0.0.1:8011:8000", "-v", f"{HERE / 'models'}:/models:ro",
           "-e", "VLLM_USE_V2_MODEL_RUNNER=1", "-e", "VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3",
           "-e", "VLLM_MAX_AUDIO_DECODE_DURATION_S=14400", "-e", "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=2000",
           "-e", "VLLM_MAX_AUDIO_DECODE_BYTES=2147483648", "-e", "HF_HUB_OFFLINE=1",
           IMAGE, "/models/cohere-transcribe-2.0-vllm", "--served-model-name", "cohere",
           "--trust-remote-code", "--max-num-seqs", "1024", "--max-num-batched-tokens", "16384",
           "--gpu-memory-utilization", "0.6"]
    if run(cmd).returncode != 0:
        sys.exit("Could not start the vLLM container.")
    for _ in range(120):
        if server_up():
            log("[Server] Cohere Transcribe 2 (vLLM) is ready.")
            return True
        time.sleep(2)
    sys.exit("The vLLM server didn't come up; see: docker logs cohere-asr")


def stop_server():
    run(["docker", "rm", "-f", CONTAINER])
    log("[Server] stopped.")


def asr(wav, language=None, timestamps=True):
    data = {"model": "cohere", "response_format": "verbose_json"}
    if language:
        data["language"] = language
    if timestamps:
        data["timestamp_granularities[]"] = "word"
    for attempt in range(3):
        try:
            with open(wav, "rb") as fh:
                r = requests.post(URL, files={"file": fh}, data=data, timeout=3600)
            if r.status_code == 400:
                return {"text": "", "words": []}        # e.g. a clip with no audio in it
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


# ---------- language ----------

STOPWORDS = {
    "en": "the and you to of is that it what this be have not we for are was on my me don't i'm",
    "es": "que de no la el y es en lo un por me se una los para te qué con mi está pero",
    "fr": "le de et la les je vous que pas est un une ce il qui ne tu c'est mais",
    "it": "di che non il è e un per mi ti si una ho lo cosa sono io questo ma",
    "pt": "que não de o a é e um você eu se do da em com para uma isso está",
    "de": "ich die der und nicht das ist du sie es zu ein was wir mit auf",
    "nl": "de het een en ik je niet dat is van wat op zijn we",
    "pl": "nie się to i w na że jest co z jak tak ja mnie",
}
STOPWORDS = {k: set(v.split()) for k, v in STOPWORDS.items()}


def detect_language(text):
    """Language of a transcript, from its script or its most common words."""
    if len(re.findall(r"[\u3040-\u30ff]", text)) > 10:
        return "ja"
    if len(re.findall(r"[\uac00-\ud7af]", text)) > 10:
        return "ko"
    if len(re.findall(r"[\u4e00-\u9fff]", text)) > 20:
        return "zh"
    if len(re.findall(r"[\u0600-\u06ff]", text)) > 20:
        return "ar"
    if len(re.findall(r"[\u0370-\u03ff]", text)) > 20:
        return "el"
    if len(re.findall(r"[ơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđ]", text.lower())) > 10:
        return "vi"
    words = re.findall(r"[a-zà-ÿ']+", text.lower())
    scores = {k: sum(w in sw for w in words) for k, sw in STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 8 else None


# ---------- subtitle lines from word timings ----------

def build_lines(words, cjk):
    """Group timed words into subtitle lines: a new line at a pause, at the end of a
    sentence (once the line has some length) or when it gets too long to read."""
    join = (lambda ws: "".join(w["word"] for w in ws).strip()) if cjk else \
           (lambda ws: " ".join(w["word"].strip() for w in ws).strip())
    max_chars, min_sentence = (32, 10) if cjk else (84, 25)
    groups, cur = [], []
    for w in words:
        if not w["word"].strip():
            continue
        if cur:
            gap = w["start"] - cur[-1]["end"]
            sentence_end = re.search(r"[.!?…。！？]$", cur[-1]["word"].strip())
            too_long = len(join(cur + [w])) > max_chars or w["end"] - cur[0]["start"] > 7
            if gap > 1.0 or (sentence_end and len(join(cur)) >= min_sentence):
                groups.append(cur)
                cur = []
            elif too_long:
                # cut at the last comma/pause mark past the halfway point, if there is one
                cut = len(cur)
                for i in range(len(cur) - 1, len(cur) // 2, -1):
                    if re.search(r"[,;:、，]$", cur[i - 1]["word"].strip()):
                        cut = i
                        break
                groups.append(cur[:cut])
                cur = cur[cut:]
        cur.append(w)
    if cur:
        groups.append(cur)

    lines = []
    for g in groups:
        start, end = g[0]["start"], g[-1]["end"]
        if g[0]["end"] - start > 1.5:          # a first word stretched over silence
            start = g[0]["end"] - 0.5
        lines.append([start, end, join(g)])
    # Stay on screen a moment after the last word, at least 0.8 s, never over the next line.
    for n, line in enumerate(lines):
        end = max(line[1] + 0.3, line[0] + 0.8)
        if n + 1 < len(lines):
            end = min(end, max(lines[n + 1][0] - 0.05, line[0] + 0.3))
        line[1] = end
    return [tuple(x) for x in lines if x[2]]


def write_srt(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for n, (a, b, t) in enumerate(lines, 1):
            f.write(f"{n}\n{C.format_timestamp(a)} --> {C.format_timestamp(b)}\n{t}\n\n")


def translate(lines, src, tgt):
    """Translate whole sentences, then share each translation back out over the lines
    the sentence was split across (in proportion to their length), so a sentence that
    runs over two lines isn't translated as two meaningless halves."""
    groups, cur = [], []
    for line in lines:
        cur.append(line)
        if re.search(r"[.!?…。！？]$", line[2].strip()) or len(cur) >= 4:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    joiner = "" if src in CJK else " "
    merged = [(g[0][0], g[-1][1], joiner.join(l[2].strip() for l in g)) for g in groups]
    with _gpu:
        done = C.translate_lines(merged, src, tgt)
    out = []
    for g, (_, _, text) in zip(groups, done):
        if len(g) == 1:
            out.append((g[0][0], g[0][1], text))
            continue
        words = text.split()
        weights = [max(1, len(l[2])) for l in g]
        total, pos = sum(weights), 0
        for n, (line, w) in enumerate(zip(g, weights)):
            take = len(words) - pos if n == len(g) - 1 else max(1, round(len(words) * w / total))
            piece = " ".join(words[pos:pos + take])
            pos += take
            out.append((line[0], line[1], piece or "..."))
    return out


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
    if already_done(info):
        return bump("skipped")
    streams = info["streams"]
    k = C.speech_track(info)
    if k is None:
        return bump("skipped")
    duration = float(info["format"].get("duration") or 0)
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
                "-ac", "1", "-ar", "16000", str(wav)]).returncode != 0:
            log(f"[Failed] {name}: couldn't extract its audio.")
            return bump("failed")

        # 1. Language: three one-minute samples, transcribed in auto mode.
        if duration > 240:
            text = []
            for frac in (0.15, 0.45, 0.75):
                clip = td / f"probe_{frac}.wav"
                run([FFMPEG, "-nostdin", "-v", "error", "-y", "-ss", str(duration * frac), "-t", "60",
                     "-i", str(wav), str(clip)])
                text.append(asr(clip, None, timestamps=False).get("text", ""))
            text = " ".join(text)
        else:
            text = asr(wav, None, timestamps=False).get("text", "")
        lang = detect_language(text)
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
        words = asr(wav, lang).get("words", [])
        if len(words) < 5:
            log(f"[Keep] {name}: Cohere found almost no speech ({len(words)} words); old AI subtitles kept.")
            return bump("kept_old")
        source = build_lines(words, lang in CJK)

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", nargs="+", required=True, help="files or folders (searched recursively)")
    ap.add_argument("-j", "--jobs", type=int, default=3, help="videos worked on at once (default 3)")
    ap.add_argument("--limit", type=int, help="stop after this many videos (for testing)")
    ap.add_argument("--dry-run", action="store_true", help="transcribe and report, but change no files")
    ap.add_argument("--keep-server", action="store_true", help="leave the vLLM server running afterwards")
    args = ap.parse_args()
    files = []
    for item in args.input:
        p = Path(item)
        files += [p] if p.is_file() else sorted(f for f in p.rglob("*.mkv") if not f.name.startswith("."))
    if args.limit:
        files = files[:args.limit]
    log(f"Regenerating AI subtitles for {len(files)} videos{' (dry run)' if args.dry_run else ''}...")
    started = start_server()
    t = time.time()
    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda f: process(f, args), files))
    finally:
        if started and not args.keep_server:
            stop_server()
    s = _stats
    log("-" * 60)
    log(f"Done {s['done']} | old subtitles kept {s['kept_old']} | skipped {s['skipped']} | "
        f"failed {s['failed']} | {time.time() - t:.0f}s")
    return 1 if s["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
