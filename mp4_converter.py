import os
import re
import subprocess
import argparse
import sys
import shutil
import json
import tempfile
import threading
import time
import gc
import requests
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from pathlib import Path
from types import SimpleNamespace
from faster_whisper import WhisperModel, BatchedInferencePipeline, decode_audio
import cohere_asr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers.utils import logging as hf_logging

# The translation models print a long loading bar and harmless weight-tying
# warnings; they bury the script's own output.
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

# --- DEFAULTS ---
DEFAULT_OUTPUT = "converted_videos"
MODEL_SIZE = "large-v3"
# AI models live in ./models (not the Hugging Face cache, which gets cleared).
# A missing model is downloaded straight into it on first use.
MODELS_DIR = Path(__file__).resolve().parent / "models"
WHISPER_REPO = ("Systran/faster-whisper-large-v3", "faster-whisper-large-v3")
# 8 (not 16) keeps peak GPU memory down; the CPU encode is the bottleneck anyway.
WHISPER_BATCH_SIZE = 8
# Video encoder: SVT-AV1 4.x from the static ffmpeg build in tools/ (the system
# ffmpeg ships SVT-AV1 2.3). Preset 6 + per-movie CRF search: 4.3 at preset 6
# gave ~12-14% smaller files than 2.3 at preset 8 at the same VMAF.
TOOLS_FFMPEG = Path(__file__).resolve().parent / "tools" / "ffmpeg" / "bin" / "ffmpeg"
ENC_FFMPEG = str(TOOLS_FFMPEG) if TOOLS_FFMPEG.exists() else "ffmpeg"
CPU_PRESET = "6"
# Each movie gets the highest CRF (smallest file) whose sampled VMAF is >= target.
TARGET_VMAF = 95.0
VMAF_MARGIN = 0.2              # aim a little above, so the whole film lands >= target
# VMAF can't reach 95 on dark scenes even near-losslessly (it tops out ~93-95
# there), so a film only has to get within this much of its own best score.
CEILING_GAP = 1.0
CRF_MIN, CRF_MAX = 16, 44
SAMPLE_POINTS = (0.15, 0.35, 0.55, 0.75)   # skips opening logos and end credits
SAMPLE_SECONDS = 20
FALLBACK_CRF = "30"            # used only if VMAF scoring is unavailable
NO_VMAF_CRF = "28"             # fixed CRF when --no-vmaf skips the VMAF search
# Working files (encoded video, lossless VMAF samples) can be several GB per
# movie; /tmp is a RAM disk here, so keep them on the system SSD instead.
WORK_DIR = "/var/tmp/ai_vid_work"
os.makedirs(WORK_DIR, exist_ok=True)
# Always-on local Whisper server (homelab/whisper/server.py); used with --no-cohere.
WHISPER_SERVER_URL = os.environ.get("WHISPER_SERVER_URL", "http://127.0.0.1:9000").rstrip("/")
# One SVT-AV1 encode can't keep 24 threads busy at 720p. Measured on 720p
# anime with 24 threads: 1 job 15.7x real time, 2 = 19.1x, 3 = 20.2x, 4 = 19.2x.
DEFAULT_JOBS = 3
# Local MarianMT models, one per translation direction (source, target).
TRANS_MODELS = {
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
    **cohere_asr.TO_ENGLISH_MODELS,
}
VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mkv", ".avi", ".mov"}
SAMPLE_RATE = 16000

# Before deleting an original (-r), the new file's duration must be within
# this many seconds, or this fraction of the source duration, whichever is larger.
DURATION_TOLERANCE_SEC = 2.0
DURATION_TOLERANCE_FRAC = 0.02

# Every ffmpeg call starts with this. -nostdin stops ffmpeg from reading the
# terminal, which garbled the shell and let keypresses reach the encoders.
FFMPEG = ["ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error"]

# Whisper language code -> (ISO 639-2 tag for MKV tracks, readable name).
LANGUAGES = {
    "en": ("eng", "English"), "es": ("spa", "Spanish"), "ja": ("jpn", "Japanese"),
    "fr": ("fra", "French"), "de": ("deu", "German"), "it": ("ita", "Italian"),
    "pt": ("por", "Portuguese"), "nl": ("nld", "Dutch"), "ru": ("rus", "Russian"),
    "uk": ("ukr", "Ukrainian"), "pl": ("pol", "Polish"), "cs": ("ces", "Czech"),
    "sk": ("slk", "Slovak"), "ro": ("ron", "Romanian"), "hu": ("hun", "Hungarian"),
    "el": ("ell", "Greek"), "tr": ("tur", "Turkish"), "ar": ("ara", "Arabic"),
    "he": ("heb", "Hebrew"), "fa": ("fas", "Persian"), "hi": ("hin", "Hindi"),
    "bn": ("ben", "Bengali"), "ur": ("urd", "Urdu"), "ta": ("tam", "Tamil"),
    "te": ("tel", "Telugu"), "zh": ("zho", "Chinese"), "yue": ("yue", "Cantonese"),
    "ko": ("kor", "Korean"), "vi": ("vie", "Vietnamese"), "th": ("tha", "Thai"),
    "id": ("ind", "Indonesian"), "ms": ("msa", "Malay"), "tl": ("tgl", "Tagalog"),
    "sv": ("swe", "Swedish"), "no": ("nor", "Norwegian"), "nn": ("nno", "Nynorsk"),
    "da": ("dan", "Danish"), "fi": ("fin", "Finnish"), "is": ("isl", "Icelandic"),
    "ca": ("cat", "Catalan"), "gl": ("glg", "Galician"), "eu": ("eus", "Basque"),
    "hr": ("hrv", "Croatian"), "sr": ("srp", "Serbian"), "bs": ("bos", "Bosnian"),
    "sl": ("slv", "Slovenian"), "bg": ("bul", "Bulgarian"), "mk": ("mkd", "Macedonian"),
    "lt": ("lit", "Lithuanian"), "lv": ("lav", "Latvian"), "et": ("est", "Estonian"),
    "ka": ("kat", "Georgian"), "hy": ("hye", "Armenian"), "az": ("aze", "Azerbaijani"),
    "kk": ("kaz", "Kazakh"), "uz": ("uzb", "Uzbek"), "sw": ("swa", "Swahili"),
    "af": ("afr", "Afrikaans"), "cy": ("cym", "Welsh"), "ga": ("gle", "Irish"),
    "la": ("lat", "Latin"), "haw": ("haw", "Hawaiian"),
}
# MKV files often use the ISO 639-2/B codes ("ger", "fre"); map them to the
# 639-2/T codes used above so those tracks are recognised.
ISO_639_2_B = {
    "ger": "deu", "fre": "fra", "dut": "nld", "cze": "ces", "slo": "slk",
    "rum": "ron", "gre": "ell", "per": "fas", "chi": "zho", "ice": "isl",
    "baq": "eus", "geo": "kat", "arm": "hye", "mac": "mkd", "may": "msa",
    "wel": "cym",
}

# env: videos, Python 3.10.11

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Translation models are loaded on first use, one per direction.
# Keep a small LRU cache so many source languages can't accumulate on the GPU.
_trans_cache = {}
_trans_order = []
_TRANS_CACHE_MAX = 4

# With --jobs > 1, several files are processed at once. They share one
# Whisper model, so GPU work (Whisper + translation) runs one file at a time;
# it is short next to the CPU encode, so this barely costs anything.
GPU_LOCK = threading.Lock()
# Show ffmpeg's live progress line only when one file runs at a time,
# otherwise two progress lines overwrite each other.
SHOW_FFMPEG_STATS = True
# Running ffmpeg processes, so Ctrl-C can stop every one of them.
_live_procs = set()
_procs_lock = threading.Lock()
_ctx = threading.local()
# Set on Ctrl-C so running workers stop at the next step instead of
# finishing their Whisper work (and starting new encodes) first.
_abort = threading.Event()
# Output paths taken by a file in this run. Two inputs with the same stem
# (a.mp4, a.avi) map to the same .mkv; with --jobs > 1 both would pass the
# exists() check and the second would overwrite the first.
_claimed = set()
_claimed_lock = threading.Lock()


class Aborted(Exception):
    pass


def check_abort():
    if _abort.is_set():
        raise Aborted("Stopped by user.")


def log(msg=""):
    """Print, prefixed with the current file's short name when files run in parallel."""
    label = getattr(_ctx, "label", None)
    if label:
        msg = msg.strip("\n")
        print(f"[{label}] {msg.lstrip()}" if msg else "", flush=True)
    else:
        print(msg, flush=True)


def short_label(path):
    m = re.search(r"S\d{1,2}E\d{1,3}", path.stem, re.IGNORECASE)
    return m.group(0).upper() if m else path.stem[:24]


def start_process(cmd):
    check_abort()
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    with _procs_lock:
        _live_procs.add(p)
        # Ctrl-C may have come (and kill_all_processes run) while starting it.
        aborted = _abort.is_set()
    if aborted:
        p.kill()
    return p


def stop_process(p):
    if p is None:
        return
    if p.poll() is None:
        p.kill()
        p.wait()
    with _procs_lock:
        _live_procs.discard(p)


def kill_all_processes():
    with _procs_lock:
        procs = list(_live_procs)
    for p in procs:
        if p.poll() is None:
            p.kill()


def local_model(repo, folder=None):
    """Path of a model in MODELS_DIR, downloading it there first if it's missing."""
    path = MODELS_DIR / (folder or repo.split("/")[-1])
    if not (path.is_dir() and any(path.iterdir())):
        from huggingface_hub import snapshot_download
        log(f"   [System] Downloading {repo} into {path} ...")
        snapshot_download(repo, local_dir=str(path))
    if not any(path.glob("*.safetensors")) and (path / "pytorch_model.bin").exists():
        fetch_safetensors(repo, path)
    return str(path)


def fetch_safetensors(repo, path):
    """Old models ship only pytorch_model.bin, a pickle format current PyTorch refuses to
    load. Hugging Face's own conversion bot (SFconvertbot) usually posts a safe
    model.safetensors copy on a pull-request branch: download that one."""
    import requests
    try:
        prs = requests.get(f"https://huggingface.co/api/models/{repo}/discussions", timeout=30).json()
        num = next((d["num"] for d in prs.get("discussions", []) if d.get("isPullRequest")
                    and (d.get("author") or {}).get("name") == "SFconvertbot"
                    and "safetensors" in d.get("title", "").lower()), None)
        if num is None:
            log(f"   [Warning] {repo}: no safetensors copy found; the model may not load.")
            return
        url = f"https://huggingface.co/{repo}/resolve/refs%2Fpr%2F{num}/model.safetensors"
        tmp = path / "model.safetensors.part"
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        tmp.rename(path / "model.safetensors")
        log(f"   [System] {repo}: using the safetensors copy from SFconvertbot (PR #{num}).")
    except Exception as e:
        log(f"   [Warning] {repo}: couldn't fetch a safetensors copy ({e}).")


def get_translation_model(src, tgt):
    """opus-mt model for one direction, loaded on first use.

    A failure isn't remembered: the next file tries again. It's raised, so the file
    fails (and is retried) instead of silently losing its translated tracks, and a
    GPU error stops the pass so a fresh process can retry.
    """
    key = (src, tgt)
    if key in _trans_cache:
        if key in _trans_order:
            _trans_order.remove(key)
        _trans_order.append(key)
        return _trans_cache[key]
    while len(_trans_cache) >= _TRANS_CACHE_MAX:
        old = _trans_order.pop(0)
        _trans_cache.pop(old, None)
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    name = TRANS_MODELS[key]
    log(f"Loading Translation Model ({name})...")
    path = local_model(name)
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(path).to(DEVICE)
    if DEVICE == "cuda":
        mdl = mdl.half()     # same translations in testing, ~4x faster than 32-bit
    _trans_cache[key] = (tok, mdl)
    _trans_order.append(key)
    log("   [System] Translation model loaded.")
    return _trans_cache[key]


def parse_arguments():
    parser = argparse.ArgumentParser(description="AI Video Dubbing & Format Converter")
    parser.add_argument("-i", "--input", type=str, nargs="+", required=True,
                        help="One or more video files or folders.")
    parser.add_argument("-o", "--output", type=str, default=DEFAULT_OUTPUT, help="Output folder path.")
    parser.add_argument("-l", "--language", type=str, default=None,
                        help="Force the spoken language (Whisper code, e.g. en, es, ja).")
    parser.add_argument("--crf", type=str, default=None,
                        help="Fixed CRF (lower = better). Default: search per movie for VMAF >= --target-vmaf.")
    parser.add_argument("--no-vmaf", action="store_true",
                        help="Skip the per-file VMAF CRF search and use a fixed CRF "
                             f"(--crf if given, otherwise {NO_VMAF_CRF}). Much faster on short clips.")
    parser.add_argument("--no-cohere", action="store_true",
                        help="Do not use Cohere vLLM ASR; use the always-on Whisper HTTP "
                             f"server ({WHISPER_SERVER_URL}) for language detection and subtitles.")
    parser.add_argument("--target-vmaf", type=float, default=TARGET_VMAF,
                        help=f"Quality target for the CRF search (default {TARGET_VMAF}).")
    parser.add_argument("-r", "--replace", action="store_true", help="Overwrite original file on success.")
    parser.add_argument("--subs-only", action="store_true",
                        help="Only add missing AI subtitles; copy video and audio without re-encoding. "
                             "Works on files that are already converted.")
    parser.add_argument("-j", "--jobs", type=int, default=DEFAULT_JOBS,
                        help=f"Files to convert at the same time (default {DEFAULT_JOBS}).")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    return args


def format_timestamp(seconds):
    millis_total = int(round(seconds * 1000))
    hours, rem = divmod(millis_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def lang_tag(code):
    """ISO 639-2 tag and a readable title for a Whisper language code."""
    return LANGUAGES.get(code, ("und", code.upper()))


def normalize_tag(tag):
    """Map a stream's language tag ('en', 'eng', 'ENG') to ISO 639-2."""
    tag = (tag or "").lower()
    if len(tag) == 2:
        return LANGUAGES.get(tag, ("und",))[0]
    return ISO_639_2_B.get(tag, tag) or "und"


def probe(file_path):
    """Return ffprobe's JSON for a file, or None if it cannot be read."""
    try:
        cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_format", "-show_streams", str(file_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        return json.loads(result.stdout)
    except Exception as e:
        log(f"   [Warning] Could not probe file: {e}")
        return None


def probe_duration(file_path):
    data = probe(file_path)
    try:
        return float(data["format"]["duration"])
    except (TypeError, KeyError, ValueError):
        return None


# Movies whose AV1 re-encode came out bigger than the original: the original is kept, and listed here
# (path, size, mtime) so later runs skip them instead of encoding them again just to discard the result.
# A changed file (different size or mtime) is converted normally again.
KEEP_ORIGINAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keep_original.json")
_keep_lock = threading.Lock()


def _load_keep_list():
    try:
        with open(KEEP_ORIGINAL_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return {}


def is_kept_original(path):
    entry = _load_keep_list().get(str(path))
    if not entry:
        return None
    st = os.stat(path)
    return entry if (entry.get("size") == st.st_size and int(entry.get("mtime", 0)) == int(st.st_mtime)) else None


def remember_kept_original(path, new_size):
    st = os.stat(path)
    with _keep_lock:
        data = _load_keep_list()
        data[str(path)] = {"size": st.st_size, "mtime": int(st.st_mtime), "av1_size": int(new_size),
                           "date": time.strftime("%Y-%m-%d")}
        tmp = KEEP_ORIGINAL_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.replace(tmp, KEEP_ORIGINAL_FILE)


def is_already_processed(info):
    tags = {k.lower(): v for k, v in info.get("format", {}).get("tags", {}).items()}
    if tags.get("comment") == "AI_PROCESSED":
        return True
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video" and stream.get("codec_name") == "av1":
            return True
    return False


def first_real_video_stream(info):
    """Index (among video streams) of the first video that is not cover art."""
    v_idx = 0
    for stream in info.get("streams", []):
        if stream.get("codec_type") != "video":
            continue
        if not stream.get("disposition", {}).get("attached_pic", 0):
            return v_idx
        v_idx += 1
    return None


def durations_match(source, output):
    tolerance = max(DURATION_TOLERANCE_SEC, source * DURATION_TOLERANCE_FRAC)
    return abs(source - output) <= tolerance


_DUB_WORDS = re.compile(r"\b(dub|dubbed|mvo|dvo|avo|voice[- ]?over|commentary)\b", re.IGNORECASE)


def speech_track(info):
    """Index (among audio streams) of the track to make subtitles from.

    Many releases put a dub first or even mark it default, so prefer the
    original-language track: flagged original, then titled "Original", then
    the default track unless it's a dub/voice-over, then the first non-dub.
    """
    audio = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio:
        return None
    title = lambda s: s.get("tags", {}).get("title") or ""
    disp = lambda s: s.get("disposition", {})
    for test in (
        lambda s: disp(s).get("original"),
        lambda s: re.search(r"\boriginal\b", title(s), re.IGNORECASE) and not _DUB_WORDS.search(title(s)),
        lambda s: disp(s).get("default") and not disp(s).get("dub") and not _DUB_WORDS.search(title(s)),
        lambda s: not disp(s).get("dub") and not _DUB_WORDS.search(title(s)),
    ):
        for k, s in enumerate(audio):
            if test(s):
                return k
    return 0


def tagged_language(info):
    """Whisper code from the speech track's language tag, if it has a usable one."""
    k = speech_track(info)
    if k is None:
        return None
    s = [st for st in info.get("streams", []) if st.get("codec_type") == "audio"][k]
    tag = (s.get("tags", {}).get("language") or "").lower()
    tag = ISO_639_2_B.get(tag, tag)
    if tag in LANGUAGES:
        return tag
    for code, (iso, _) in LANGUAGES.items():
        if iso == tag:
            return code
    return None


def detect_language(model, audio_path):
    log("   [Auto-Detect] Listening to speech from across the file...")
    audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
    # Take 2 minutes from each of 3 points, then let VAD keep only speech, so
    # music, silence and fight noise don't decide the language.
    window = SAMPLE_RATE * 120
    if len(audio) > window * 3:
        starts = [int(len(audio) * p) for p in (0.15, 0.45, 0.75)]
        audio = np.concatenate([audio[s:s + window] for s in starts])
    lang, prob, _ = model.detect_language(audio=audio, vad_filter=True, language_detection_segments=4)
    log(f"   [Auto-Detect] Detected: {lang.upper()} ({prob:.0%} confidence)")
    return lang


def detect_language_server(audio_path, duration, tmp):
    """Ask the always-on Whisper server for the spoken language, with 3 probes for longer clips."""
    if duration and duration > 60:
        points = [(duration * p, 30) for p in (0.2, 0.5, 0.8)]
    else:
        points = [(0, None)]
    votes = {}
    for i, (start, length) in enumerate(points):
        clip = Path(tmp) / f"langprobe_srv{i}.wav"
        cmd = FFMPEG + []
        if start:
            cmd += ["-ss", f"{start:.2f}"]
        if length:
            cmd += ["-t", str(length)]
        cmd += ["-i", str(audio_path), "-ac", "1", "-ar", str(SAMPLE_RATE), str(clip)]
        subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, capture_output=True)
        try:
            for attempt in range(8):
                check_abort()
                try:
                    with open(clip, "rb") as fh:
                        r = requests.post(f"{WHISPER_SERVER_URL}/detect-language",
                                          files={"audio_file": (clip.name, fh, "audio/wav")},
                                          timeout=(10, 120))
                    if r.status_code == 503:
                        raise requests.RequestException("Whisper server busy")
                    r.raise_for_status()
                    j = r.json()
                    break
                except requests.RequestException as e:
                    if attempt == 7:
                        raise
                    wait = min(30, 5 * (attempt + 1))
                    log(f"   [Warning] Whisper server language detection failed ({e}); "
                        f"retrying in {wait}s...")
                    time.sleep(wait)
        finally:
            clip.unlink(missing_ok=True)
        lang = (j.get("language_code") or "").strip().lower()
        if lang and lang != "und":
            votes[lang] = votes.get(lang, 0.0) + float(j.get("confidence") or 0)
    if not votes:
        return None
    best = max(votes, key=votes.get)
    log(f"   [Auto-Detect] Whisper server hears: {best.upper()} "
        f"({votes[best] / len(points):.0%} confidence)")
    return best


def transcribe_server(audio_path, language, task):
    """Transcribe/translate through the always-on Whisper HTTP server."""
    log(f"   [Whisper server] Generating {task} ({language})...")
    endpoint = "v1/audio/translations" if task == "translate" else "v1/audio/transcriptions"
    data = {"model": "whisper-1", "response_format": "verbose_json",
            "timestamp_granularities[]": "word"}
    if task == "transcribe" and language:
        data["language"] = language
    for attempt in range(8):
        check_abort()
        try:
            with open(audio_path, "rb") as fh:
                r = requests.post(
                    f"{WHISPER_SERVER_URL}/{endpoint}",
                    files={"file": (Path(audio_path).name, fh, "audio/wav")},
                    data=data, timeout=(10, 7200))
            if r.status_code == 503:
                raise requests.RequestException("Whisper server busy")
            r.raise_for_status()
            break
        except requests.RequestException as e:
            if attempt == 7:
                raise
            wait = min(30, 5 * (attempt + 1))
            log(f"   [Warning] Whisper server failed ({e}); retrying in {wait}s...")
            time.sleep(wait)
    result = r.json()
    segments = []
    for seg in result.get("segments", []):
        words = [SimpleNamespace(word=w.get("word", ""), start=float(w.get("start", 0)),
                                 end=float(w.get("end", 0)))
                 for w in seg.get("words") or []]
        segments.append(SimpleNamespace(start=float(seg["start"]), end=float(seg["end"]),
                                        text=seg.get("text", ""), words=words or None))
    lines = []
    for seg in segments:
        check_abort()
        lines.extend(split_on_words(seg))
    return tidy_timings([line for line in lines if line[2]])


def transcribe_any(audio_path, language, task, use_server=False):
    if use_server:
        return transcribe_server(audio_path, language, task)
    return transcribe(load_whisper()[1], audio_path, language, task)


def transcribe(pipeline, audio_path, language, task):
    """Run Whisper; return a list of (start, end, text) with empty lines dropped."""
    log(f"   [Whisper] Generating {task} ({language})...")
    segments, _ = pipeline.transcribe(
        str(audio_path), language=language, task=task, beam_size=5,
        batch_size=WHISPER_BATCH_SIZE, vad_filter=True,
        # Real per-line timestamps instead of one per ~30 s VAD chunk.
        without_timestamps=False,
        # Per-word timings: a line's own start/end are often stretched over the
        # silence or music before it (a first line shown from 0:07 to 3:26).
        word_timestamps=True,
    )
    lines = []
    for s in segments:
        check_abort()
        lines.extend(split_on_words(s))
    return tidy_timings([line for line in lines if line[2]])


SUB_PAUSE_SPLIT = 1.5      # a gap this long between words starts a new subtitle line
SUB_MIN_SHOW = 0.8         # shortest time a line stays on screen (seconds)
SUB_LINGER = 0.3           # keep a line up this long after its last word
SUB_FIRST_WORD_MAX = 1.5   # a first word "lasting" longer than this was stretched over silence
SUB_MAX_CHARS = 84         # about two lines of text on screen
SUB_MAX_SECS = 6.0         # longest a single line should stay up while speech continues


def split_on_words(seg):
    """(start, end, text) lines for one Whisper segment, timed from its words."""
    words = [w for w in (seg.words or []) if w.word.strip()]
    if not words:
        return [(seg.start, seg.end, seg.text.strip())]
    # 1. Split at long pauses between words.
    groups, cur = [], [words[0]]
    for w in words[1:]:
        if w.start - cur[-1].end > SUB_PAUSE_SPLIT:
            groups.append(cur)
            cur = [w]
        else:
            cur.append(w)
    groups.append(cur)
    # 2. A 1-2 word piece split off the front of a chunk, not ending a sentence,
    #    is almost always a word whose timing Whisper misplaced ("Can ... you
    #    tell me"): its text joins the words after it,
    #    but the line is timed from those words, not from the stray one.
    timed, carry = [], []
    for n, g in enumerate(groups):
        unfinished = g[-1].word.strip()[-1:] not in ".!?\u2026"
        if n == 0 and len(g) <= 2 and unfinished and n + 1 < len(groups):
            carry += g
            continue
        start = g[0].start
        # Whisper often stretches the first word of a chunk back over the
        # silence before it: trust its end, not its start.
        if g[0].end - start > SUB_FIRST_WORD_MAX:
            start = g[0].end - 0.5
            g = [SimpleNamespace(word=g[0].word, start=start, end=g[0].end)] + g[1:]
        # Re-time the stray words onto the speech they belong to.
        moved = [SimpleNamespace(word=w.word, start=start, end=start) for w in carry]
        timed.append((start, moved + g))
        carry = []
    # 3. Break long lines into readable pieces, each timed from its own words.
    out = []
    for start, g in timed:
        for k, piece in enumerate(split_long(g)):
            s = start if k == 0 else piece[0].start
            out.append((s, piece[-1].end, "".join(w.word for w in piece).strip()))
    return out


def split_long(words):
    """Split a run of words into pieces of at most ~2 lines / 6 s, preferring punctuation."""
    pieces, cur = [], []
    for w in words:
        cur.append(w)
        text = "".join(x.word for x in cur).strip()
        if len(cur) > 1 and (len(text) >= SUB_MAX_CHARS or cur[-1].end - cur[0].start >= SUB_MAX_SECS):
            cut = len(cur)
            for i in range(len(cur) - 1, len(cur) // 2, -1):
                if cur[i - 1].word.strip()[-1:] in ".,!?;:…":
                    cut = i
                    break
            pieces.append(cur[:cut])
            cur = cur[cut:]
    if cur:
        if pieces and len(cur) <= 2:
            pieces[-1].extend(cur)       # a 1-2 word leftover reads better with the line before
        else:
            pieces.append(cur)
    return pieces


def tidy_timings(lines):
    """Give every line a sensible on-screen time without overlapping the next one."""
    lines = sorted(lines, key=lambda l: l[0])
    out = []
    for n, (start, end, text) in enumerate(lines):
        # Reading-speed cap: about 15 characters a second plus 2 s, so a line
        # can never sit on screen through minutes of silence.
        longest = 2.0 + len(text) / 15
        if end - start > longest:
            start = end - longest
        end = max(end + SUB_LINGER, start + SUB_MIN_SHOW)
        if n + 1 < len(lines):
            end = min(end, max(lines[n + 1][0] - 0.05, start + 0.3))
        out.append((max(0.0, start), end, text))
    return out


# "Mr." / "Dr." etc. end in a full stop but don't end the sentence: splitting there made
# opus-mt translate "Mr." and "Ravetti!" separately ("El Sr. ¡Ravetti!").
_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "mt", "vs", "etc", "lt", "col",
                  "gen", "sgt", "capt", "rev", "no", "ft", "sra", "srta", "dra", "ud", "uds", "mme", "mlle"}


def split_sentences(text):
    """Split text at sentence ends (. ! ? …), but not after common abbreviations or initials."""
    parts = re.split(r"(?<=[.!?…])\s+", text)
    out = []
    for part in parts:
        if out:
            last = re.findall(r"([A-Za-zÀ-ÿ]+)\.$", out[-1])
            if last and (last[0].lower() in _ABBREVIATIONS or len(last[0]) == 1):
                out[-1] = f"{out[-1]} {part}"
                continue
        if part:
            out.append(part)
    return out


def translate_lines(lines, src, tgt):
    """Translate (start, end, text) lines locally, keeping their timings."""
    log(f"   [Transformer] Translating {src.upper()} -> {tgt.upper()} locally (batched)...")
    tok, mdl = get_translation_model(src, tgt)
    if mdl is None:
        log("   [Warning] Translation model unavailable; skipping this subtitle track.")
        return []

    # opus-mt tends to drop the second sentence of a line, so translate
    # sentence by sentence and join each line back together.
    pieces, owners = [], []
    for n, line in enumerate(lines):
        for sentence in split_sentences(line[2]):
            pieces.append(sentence)
            owners.append(n)

    # Batch sentences of similar length together (far less padding), then put
    # the results back in their original order.
    order = sorted(range(len(pieces)), key=lambda i: len(pieces[i]))
    translated = [None] * len(pieces)
    batch_size = 64
    for i in range(0, len(order), batch_size):
        check_abort()
        idx = order[i:i + batch_size]
        inputs = tok([pieces[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                     max_length=512).to(mdl.device)
        with torch.inference_mode():
            out = mdl.generate(**inputs, max_length=512, num_beams=4)
        for j, text in zip(idx, tok.batch_decode(out, skip_special_tokens=True)):
            translated[j] = text

    joined = [[] for _ in lines]
    for n, text in zip(owners, translated):
        joined[n].append(text)
    return [(start, end, " ".join(parts)) for (start, end, _), parts in zip(lines, joined)]


def write_srt(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for n, (start, end, text) in enumerate(lines, 1):
            f.write(f"{n}\n{format_timestamp(start)} --> {format_timestamp(end)}\n{text}\n\n")


AI_TITLE_MARK = "(AI "
TEXT_SUB_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
_SRT_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def is_ai_track(stream, legacy=False):
    """True for subtitle tracks this script made.

    legacy: the file was converted by the old version of this script, which
    dropped the file's own subtitles and added untitled SRT tracks; so any
    untitled SRT track in such a file is an AI one.
    """
    title = stream.get("tags", {}).get("title") or ""
    if AI_TITLE_MARK in title:
        return True
    return legacy and not title and stream.get("codec_name") == "subrip"


def ai_track_langs(existing_subs, legacy=False):
    """ISO 639-2 tags of subtitle tracks this script added on an earlier run."""
    return {normalize_tag(s.get("tags", {}).get("language")) for s in existing_subs if is_ai_track(s, legacy)}


def human_english_sub(existing_subs, legacy=False):
    """Index (among subtitle streams) of the file's own full English text track, if any."""
    for i, s in enumerate(existing_subs):
        if (normalize_tag(s.get("tags", {}).get("language")) == "eng"
                and s.get("codec_name") in TEXT_SUB_CODECS
                and not is_ai_track(s, legacy)
                and not s.get("disposition", {}).get("forced", 0)):
            return i
    return None


def read_sub_track(file_path, sub_index, tmp):
    """Extract a text subtitle track as (start, end, text) lines, formatting removed."""
    srt = tmp / f"existing_{sub_index}.srt"
    subprocess.run(FFMPEG + ["-i", str(file_path), "-map", f"0:s:{sub_index}", "-f", "srt", str(srt)], check=True)
    lines = []
    for block in re.split(r"\n\s*\n", srt.read_text(encoding="utf-8", errors="replace").replace("\r", "")):
        rows = block.strip().split("\n")
        for n, row in enumerate(rows):
            m = _SRT_TIME.search(row)
            if not m:
                continue
            g = [int(x) for x in m.groups()]
            start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
            end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
            text = " ".join(rows[n + 1:])
            text = re.sub(r"<[^>]+>|\{[^}]*\}", "", text).replace("\\N", " ")
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                lines.append((start, end, text))
            break
    return lines


def make_subtitles(audio_path, lang, file_path, existing_subs, tmp, legacy=False, no_cohere=False):
    """Build AI subtitle tracks for a video; return [(srt path, tag, title)].

    Every file gets the spoken language, English and Spanish. The file's own
    tracks are always kept; a language is only skipped when an AI track for
    it was already added on an earlier run. Spanish is translated from the
    file's own English subtitles when it has them (human-written, so the best
    source), otherwise from the AI English.
    """
    wanted = list(dict.fromkeys([lang, "en", "es"]))
    done = ai_track_langs(existing_subs, legacy)
    todo = [code for code in wanted if lang_tag(code)[0] not in done]
    if len(todo) < len(wanted):
        skipped = [c.upper() for c in wanted if c not in todo]
        log(f"   [Subtitles] Already has AI {', '.join(skipped)} subtitles.")
    if not todo:
        return []

    cache = {}

    def source():
        if "source" not in cache:
            if not no_cohere and lang in cohere_asr.COHERE_LANGS:
                cache["source"] = cohere_lines(audio_path, lang)
            else:
                cache["source"] = transcribe_any(audio_path, lang, "transcribe", no_cohere)
        return cache["source"]

    def english():
        if "en" not in cache:
            if lang == "en":
                cache["en"] = source()
            elif (lang, "en") in TRANS_MODELS:
                cache["en"] = translate_text(source(), lang, "en")
            else:
                # Whisper large-v3 translates any language straight to English.
                cache["en"] = transcribe_any(audio_path, lang, "translate", no_cohere)
        return cache["en"]

    def spanish():
        if lang == "es":
            return source(), "AI transcribed"
        human = human_english_sub(existing_subs, legacy)
        if human is not None:
            lines = read_sub_track(file_path, human, tmp)
            if lines:
                log("   [Subtitles] Translating the file's own English subtitles to Spanish.")
                return translate_text(lines, "en", "es"), "AI translated from English subs"
        return translate_text(english(), "en", "es"), "AI translated"

    out = []
    for code in todo:
        if code == lang:
            lines, note = source(), "AI transcribed"
        elif code == "en":
            lines, note = english(), "AI translated"
        else:
            lines, note = spanish()
        if not lines:
            continue
        if len(lines[0]) > 3:
            # Speaker-labelled lines (from Cohere): pair quick exchanges as "- a / - b",
            # choosing the pairs from the spoken-language lines so every track matches.
            if "pairs" not in cache:
                cache["pairs"] = cohere_asr.dash_pairs(source(), lang in cohere_asr.CJK)
            same_shape = len(lines) == len(source())
            lines = cohere_asr.apply_dashes(lines, cache["pairs"] if same_shape else [])
        path = tmp / f"{code}.srt"
        write_srt(path, lines)
        tag, name = lang_tag(code)
        out.append((path, tag, f"{name} ({note})"))
    return out


def opus_bitrates(streams):
    """Per-track Opus bitrate options: 128k is fine for stereo, thin for surround."""
    opts = []
    audio = [st for st in streams if st.get("codec_type") == "audio"]
    for k, st in enumerate(audio):
        ch = st.get("channels") or 2
        kbps = {1: 64, 2: 128, 6: 320, 8: 448}.get(ch, min(64 * ch, 512))
        opts += [f"-b:a:{k}", f"{kbps}k"]
    return opts


_gpu_failed = threading.Event()


def is_gpu_failure(e):
    msg = str(e).lower()
    return any(k in msg for k in ("cuda", "cudnn", "cublas", "out of memory", "invalid device"))


def choose_crf(file_path, video_index, duration, tmp):
    """Return (crf, sampled VMAF): the highest CRF whose sample VMAF >= target.

    Short lossless samples are cut from the movie, so encodes and references line
    up frame for frame; each candidate CRF is scored on all samples (mean VMAF).
    """
    target = TARGET_VMAF + VMAF_MARGIN
    if duration <= SAMPLE_SECONDS * len(SAMPLE_POINTS) * 1.5:
        points = [(0.0, max(duration, 1.0))]
    else:
        points = [(duration * p, SAMPLE_SECONDS) for p in SAMPLE_POINTS]
    refs = []
    for i, (start, length) in enumerate(points):
        ref = tmp / f"vmaf_sample{i}.mkv"
        subprocess.run(FFMPEG + ["-ss", f"{start:.2f}", "-t", f"{length:.2f}", "-i", str(file_path),
                                 "-map", f"0:v:{video_index}", "-an", "-sn", "-c:v", "ffv1", "-level", "3", str(ref)],
                       check=True, stdin=subprocess.DEVNULL)
        refs.append(ref)

    def score(c):
        vals = []
        for ref in refs:
            check_abort()
            out = ref.with_name(f"{ref.stem}.crf{c}.mkv")
            subprocess.run([ENC_FFMPEG, "-nostdin", "-y", "-hide_banner", "-loglevel", "error", "-i", str(ref),
                            "-c:v", "libsvtav1", "-preset", CPU_PRESET, "-crf", str(c), str(out)],
                           check=True, stdin=subprocess.DEVNULL, capture_output=True)
            r = subprocess.run([ENC_FFMPEG, "-nostdin", "-hide_banner", "-i", str(out), "-i", str(ref),
                                "-lavfi", "[0:v][1:v]libvmaf=n_threads=8", "-f", "null", "-"],
                               capture_output=True, text=True, stdin=subprocess.DEVNULL)
            out.unlink(missing_ok=True)
            m = re.search(r"VMAF score: ([\d.]+)", r.stderr)
            if not m:
                raise RuntimeError("VMAF scoring unavailable")
            vals.append(float(m.group(1)))
        return sum(vals) / len(vals)

    tried = {}
    try:
        # The best this film can score (near-lossless). Dark films top out below 95.
        tried[CRF_MIN] = ceiling = score(CRF_MIN)
        target = min(TARGET_VMAF + VMAF_MARGIN, ceiling - CEILING_GAP)
        c = 34
        for _ in range(8):
            tried[c] = score(c)
            good = [k for k, v in tried.items() if v >= target]
            bad = [k for k, v in tried.items() if v < target]
            lo = max(good) if good else CRF_MIN - 1        # highest CRF known to pass
            hi = min(bad) if bad else CRF_MAX + 1          # lowest CRF known to fail
            if hi - lo <= 1:
                break
            c = (lo + hi) // 2
    except RuntimeError as e:
        log(f"   [Warning] CRF search failed ({e}); using CRF {FALLBACK_CRF}.")
        return FALLBACK_CRF, None
    finally:
        for ref in refs:
            ref.unlink(missing_ok=True)
    good = [k for k, v in tried.items() if v >= target]
    best = max(good) if good else min(tried)
    steps = ", ".join(f"{k}:{tried[k]:.1f}" for k in sorted(tried))
    log(f"   [Quality] CRF {best} -> sampled VMAF {tried[best]:.2f} (target {target:.2f}, film's best "
        f"{tried[CRF_MIN]:.2f}; tried {steps})")
    return str(best), tried[best]


FRAME_LOSS_MAX = 0.001   # more than 0.1% fewer frames than the source = not verified
DAMAGED_LOSS_MAX = 0.02  # ...unless the source is damaged and at most 2% are missing
DAMAGED_MIN_ERRORS = 10  # decode errors in the source that count as "damaged"
RECENT_FILE_SECS = 600   # skip files changed this recently: they may still be copying in


def source_decode_errors(path, index):
    """Decode the source's video and count decoder error lines (slow; only used on frame loss)."""
    r = subprocess.run(["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                        "-map", f"0:v:{index}", "-f", "null", "-"],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return sum(1 for line in r.stderr.splitlines() if line.strip())


def count_video_frames(path, index):
    """Number of packets in the given video stream (demux only, no decoding)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", f"v:{index}", "-count_packets",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    try:
        return int(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def video_duration(info, index):
    """Length of the chosen video stream (the container's length can be wrong)."""
    vids = [s for s in info.get("streams", []) if s.get("codec_type") == "video"
            and not s.get("disposition", {}).get("attached_pic")]
    fmt = float(info.get("format", {}).get("duration") or 0)
    try:
        stream = vids[index]
    except (IndexError, TypeError):
        return fmt
    d = None
    try:
        d = float(stream.get("duration"))
    except (TypeError, ValueError):
        # MKV keeps per-track lengths in a DURATION tag ("02:19:43.376000000") instead
        tag = {k.lower(): v for k, v in stream.get("tags", {}).items()}.get("duration")
        m = re.match(r"(\d+):(\d+):([\d.]+)", tag or "")
        if m:
            d = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    if not d:
        return fmt
    return min(d, fmt) if fmt else d


def last_video_pts(path, index):
    """Timestamp of the last video packet (demux only): where the video really ends."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", f"v:{index}", "-show_entries",
                        "packet=pts_time", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    vals = [float(x) for x in r.stdout.split() if x not in ("", "N/A")]
    return max(vals) if vals else None


def source_fingerprint(path):
    """(size, mtime) of a file, or None if it's gone: tells us if it changed under us."""
    try:
        st = path.stat()
        return (st.st_size, st.st_mtime_ns)
    except FileNotFoundError:
        return None


def move_into_place(src, dest):
    """Move src to dest without ever leaving a half-written file at dest.

    The copy (which may cross filesystems) goes to a .partial name next to
    dest; only the final rename, which is atomic, puts it at dest.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    shutil.move(str(src), str(partial))
    os.replace(partial, dest)


def process_video_parallel(file_path, input_root, output_folder, forced_lang, crf,
                           replace_original, subs_only=False, no_cohere=False):
    filename = file_path.name
    if _abort.is_set():      # stopping (Ctrl-C or GPU failure): don't start queued files
        return
    if not SHOW_FFMPEG_STATS:
        _ctx.label = short_label(file_path)

    # The library may be reorganised while a long run is going: a file listed
    # at the start can be gone (or moved) by the time its turn comes.
    if not file_path.exists():
        log(f"   [Skip] {filename}: no longer exists (moved or deleted since the run started).")
        return
    source_stamp = source_fingerprint(file_path)
    # A file written in the last few minutes may still be arriving (Sonarr and
    # Radarr import by copying): leave it for the next pass.
    age = time.time() - source_stamp[1] / 1e9 if source_stamp else 0
    if age < RECENT_FILE_SECS:
        log(f"   [Skip] {filename}: changed {age / 60:.0f} min ago, may still be copying; "
            "it will be picked up on the next pass.")
        return

    info = probe(file_path)
    if not info:
        log(f"   [Skip] {filename}: ffprobe could not read it.")
        return
    if not subs_only and is_kept_original(file_path):
        log(f"   [Skip] {filename}: its AV1 version was bigger than the original, so the original is kept "
            f"(listed in keep_original.json).")
        return
    if not subs_only and is_already_processed(info):
        log(f"   [Skip] {filename} is already AV1 or tagged as processed (use --subs-only to add subtitles).")
        return

    video_index = first_real_video_stream(info)
    if video_index is None:
        log(f"   [Skip] {filename}: no video stream found.")
        return
    streams = info.get("streams", [])
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    existing_subs = [s for s in streams if s.get("codec_type") == "subtitle"]
    has_attachments = any(s.get("codec_type") == "attachment" for s in streams)
    # Converted by the old version of this script (see is_ai_track).
    format_tags = {k.lower(): v for k, v in info.get("format", {}).get("tags", {}).items()}
    legacy = (format_tags.get("comment") == "AI_PROCESSED"
              and not any(is_ai_track(s) for s in existing_subs))
    if subs_only and not has_audio:
        log(f"   [Skip] {filename}: no audio, so no subtitles to make.")
        return
    if subs_only:
        # Decide from the file's own tracks before extracting any audio: a converted library is
        # mostly files that already have every AI track, and extracting a whole soundtrack just
        # to skip it afterwards costs minutes of disk reading per movie.
        done_ai = ai_track_langs(existing_subs, legacy)
        spoken = tagged_language(info)
        wanted = {lang_tag(c)[0] for c in dict.fromkeys([spoken, "en", "es"])} if spoken else {"eng", "spa"}
        if done_ai and wanted <= done_ai and (spoken or is_already_processed(info)):
            log(f"   [Skip] {filename}: already has its AI subtitles.")
            return

    # Mirror the input folder structure so same-named files in different
    # subfolders don't collide in the output folder.
    rel = file_path.relative_to(input_root).with_suffix(".mkv")
    final_output_path = Path(output_folder) / rel
    replace_dest = file_path.with_suffix(".mkv")

    if replace_original:
        if replace_dest != file_path and replace_dest.exists():
            log(f"   [Skip] {filename}: -r would overwrite existing {replace_dest.name}.")
            return
        # An earlier run converted this but couldn't verify it (e.g. frames lost to
        # damage in the source) and kept the original: don't redo it every pass.
        if final_output_path.exists():
            log(f"   [Skip] {filename}: an unverified conversion is waiting in {final_output_path.parent}; "
                "review it there.")
            return
    elif final_output_path.exists():
        log(f"Skipping {filename} (Already exists in output folder)")
        return

    claim = (replace_dest if replace_original else final_output_path).resolve()
    with _claimed_lock:
        taken = claim in _claimed
        _claimed.add(claim)
    if taken:
        log(f"   [Skip] {filename}: another file in this run also writes {claim.name}.")
        return

    log(f"\n=== Processing: {filename} ===")

    with tempfile.TemporaryDirectory(prefix="ai_vid_", dir=WORK_DIR) as tmpdir_str:
        tmp = Path(tmpdir_str)
        audio_temp_for_ai = tmp / "audio_mono.wav"
        video_temp = tmp / "video.mkv"
        audio_opus_temp = tmp / "audio.mka"
        muxed_temp = tmp / "muxed.mkv"
        subtitles = []  # (srt path, ISO 639-2 tag, track title)

        video_process = None
        audio_process = None
        success = False

        try:
            # 1. EXTRACT AUDIO FOR AI
            if has_audio:
                log("   [Step 1] Extracting audio for AI analysis...")
                extract_cmd = FFMPEG + [
                    "-err_detect", "ignore_err",
                    "-i", str(file_path),
                    "-map", f"0:a:{speech_track(info)}", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
                    # only as long as the video: a broken audio track can run hours past the film
                    *(["-t", f"{video_duration(info, video_index):.3f}"] if video_index is not None and video_duration(info, video_index) else []),
                    str(audio_temp_for_ai),
                ]
                subprocess.run(extract_cmd, check=True)
            else:
                log("   [Step 1] No audio stream: skipping audio and subtitles.")

            if not subs_only:
                log("   [Step 2] Launching Parallel Tasks:")

                # Pick the CRF: the smallest file whose sampled VMAF meets the target.
                if crf is None:
                    dur = video_duration(info, video_index)
                    crf_used, vmaf_pred = choose_crf(file_path, video_index, dur, tmp)
                else:
                    crf_used, vmaf_pred = str(crf), None

                # Task A: video (first real video stream only; cover art is skipped)
                video_cmd = [ENC_FFMPEG] + FFMPEG[1:] + (["-stats"] if SHOW_FFMPEG_STATS else []) + [
                    "-err_detect", "ignore_err",
                    "-fflags", "+genpts+discardcorrupt", "-ignore_unknown",
                    "-i", str(file_path),
                    "-map", f"0:v:{video_index}",
                    # Keep every frame with its source timing. Without this, MKVs with
                    # millisecond timestamps get a wrong frame-rate guess (e.g. 500/21)
                    # and ~0.7% of frames are silently dropped as "duplicates".
                    "-fps_mode", "passthrough", "-enc_time_base:v", "demux",
                    "-c:v", "libsvtav1", "-preset", CPU_PRESET, "-crf", crf_used,
                    "-an",
                    str(video_temp),
                ]
                video_process = start_process(video_cmd)

            # Task B: audio (every audio track; aformat folds odd layouts such
            # as 5.1(side) into ones libopus accepts)
            if has_audio and not subs_only:
                audio_cmd = FFMPEG + [
                    "-err_detect", "ignore_err",
                    "-i", str(file_path),
                    "-map", "0:a",
                    "-af", "aformat=channel_layouts=7.1|5.1|stereo|mono",
                    "-c:a", "libopus", *opus_bitrates(streams),
                    str(audio_opus_temp),
                ]
                audio_process = start_process(audio_cmd)

            if has_audio:
                # Task C: AI subtitles (GPU; one file at a time)
                with GPU_LOCK:
                    check_abort()
                    if forced_lang:
                        log(f"   [Config] Language forced to: {forced_lang.upper()}")
                        lang = forced_lang
                    elif tagged_language(info):
                        lang = tagged_language(info)
                        log(f"   [Config] Audio track is tagged as: {lang.upper()}")
                    elif no_cohere:
                        dur = video_duration(info, video_index) or 0
                        lang = detect_language_server(audio_temp_for_ai, dur, tmp)
                        if not lang:
                            raise RuntimeError("Whisper server could not determine the spoken language.")
                    else:
                        dur = video_duration(info, video_index) or 0
                        lang = cohere_asr.file_language(audio_temp_for_ai, dur, tmp, ENC_FFMPEG)
                        if lang:
                            log(f"   [Auto-Detect] Cohere hears: {lang.upper()}")
                        else:
                            lang = detect_language(load_whisper()[0], audio_temp_for_ai)
                    try:
                        subtitles = make_subtitles(audio_temp_for_ai, lang, file_path, existing_subs, tmp,
                                                   legacy, no_cohere=no_cohere)
                    finally:
                        # Torch keeps freed GPU memory reserved; hand it back so Whisper
                        # (CTranslate2) can't run out of memory on a later movie.
                        gc.collect()
                        if DEVICE == "cuda":
                            torch.cuda.empty_cache()

                if subs_only and not subtitles:
                    log(f"   [Skip] {filename}: no subtitles to add.")
                    success = True
                    return

                if not subs_only:
                    log("   [AI Task] Completed. Waiting for Video/Audio encoding to finish...")

            if not subs_only:
                video_rc = video_process.wait()
                if video_rc != 0:
                    raise RuntimeError(f"Video encoding failed (exit code {video_rc})")
                if audio_process is not None:
                    audio_rc = audio_process.wait()
                    if audio_rc != 0:
                        raise RuntimeError(f"Audio encoding failed (exit code {audio_rc})")
                log("   [Encoding] All streams ready.")

            # The original is read again for its subtitles/chapters: stop here if it
            # was moved, changed or deleted while we were encoding.
            if source_fingerprint(file_path) != source_stamp:
                log(f"   [Skip] {filename}: moved, changed or deleted during conversion; result discarded.")
                success = True
                return

            # 3. MUX (into the temp dir; moved into place only once it's complete)
            log("   [Step 3] Muxing final MKV...")
            # Original file first: its subtitles, fonts, chapters and tags are kept.
            if subs_only:
                # Video and audio copied untouched from the original.
                inputs = [file_path]
                maps = ["-map", "0:v", "-map", "0:a"]
            else:
                inputs = [file_path, video_temp]
                maps = ["-map", "1:v"]
                if audio_process is not None:
                    inputs.append(audio_opus_temp)
                    maps += ["-map", f"{len(inputs) - 1}:a"]

            sub_options = []
            out_sub = 0
            for i, s in enumerate(existing_subs):
                maps += ["-map", f"0:s:{i}"]
                # MP4 text subtitles can't be copied into MKV as-is.
                codec = "srt" if s.get("codec_name") == "mov_text" else "copy"
                sub_options += [f"-c:s:{out_sub}", codec]
                out_sub += 1
            if has_attachments:
                maps += ["-map", "0:t"]
                sub_options += ["-c:t", "copy"]

            for srt, tag, title in subtitles:
                inputs.append(srt)
                maps += ["-map", str(len(inputs) - 1)]
                sub_options += [
                    f"-c:s:{out_sub}", "srt",
                    f"-metadata:s:s:{out_sub}", f"language={tag}",
                    f"-metadata:s:s:{out_sub}", f"title={title}",
                ]
                if not no_cohere and lang in cohere_asr.COHERE_LANGS:
                    # marks tracks made with Cohere, so regen_subs.py leaves them alone
                    sub_options += [f"-metadata:s:s:{out_sub}", f"AI_ENGINE={cohere_asr.ENGINE_TAG}"]
                out_sub += 1

            mux_cmd = list(FFMPEG)
            for inp in inputs:
                mux_cmd += ["-i", str(inp)]
            mux_cmd += maps
            mux_cmd += ["-map_metadata", "0", "-map_chapters", "0"]
            mux_cmd += ["-c:v", "copy", "-c:a", "copy"]
            mux_cmd += sub_options
            if not subs_only:
                # Only mark files whose video was actually converted, so a
                # later normal run still converts a --subs-only file.
                mux_cmd += ["-metadata", "comment=AI_PROCESSED", "-metadata", f"AI_CRF={crf_used}"]
                if vmaf_pred is not None:
                    mux_cmd += ["-metadata", f"AI_VMAF_SAMPLED={vmaf_pred:.2f}"]
            mux_cmd += [str(muxed_temp)]

            subprocess.run(mux_cmd, check=True)

            if not (muxed_temp.exists() and muxed_temp.stat().st_size > 0):
                raise RuntimeError("Muxing produced no output.")

            # 4. VERIFY: ignore_err/discardcorrupt can let a truncated encode
            # exit with code 0, so compare durations.
            src_dur = probe_duration(file_path)
            out_dur = probe_duration(muxed_temp)
            if src_dur is None or out_dur is None:
                verified = False
                log("   [Warning] Could not read durations to verify the output.")
            else:
                verified = durations_match(src_dur, out_dur)
                if not verified:
                    log(f"   [Warning] Duration mismatch: source {src_dur:.1f}s, output {out_dur:.1f}s.")
                    # The container can claim more than the video holds (cover-art streams,
                    # broken audio timestamps, or a truncated recovered file). Compare with
                    # where the source's video actually ends.
                    src_video_end = last_video_pts(file_path, video_index)
                    if src_video_end and durations_match(src_video_end, out_dur):
                        verified = True
                        log(f"   [Verify] The source's video itself ends at {src_video_end:.1f}s, matching the "
                            "output; the source container is longer than its video (possibly truncated).")
            # Same length isn't enough: dropped frames keep the duration. Compare frame counts.
            if verified and not subs_only:
                src_n = count_video_frames(file_path, video_index)
                out_n = count_video_frames(muxed_temp, 0)
                if src_n and out_n is not None and out_n < src_n * (1 - FRAME_LOSS_MAX):
                    loss = 1 - out_n / src_n
                    log(f"   [Warning] Frames lost: source {src_n}, output {out_n} ({100*loss:.2f}%).")
                    # Recovered files often have zeroed stretches no decoder can read:
                    # if the source itself is damaged, the lost frames were already broken.
                    errs = source_decode_errors(file_path, video_index) if loss <= DAMAGED_LOSS_MAX else 0
                    if errs >= DAMAGED_MIN_ERRORS:
                        log(f"   [Verify] Source has {errs} decode errors (damaged); the lost frames were "
                            "unreadable there too. Accepting the new file.")
                    else:
                        verified = False

            # 5. PLACE THE RESULT, but only if the source is still where it was
            # and unchanged; otherwise the library changed under us mid-conversion.
            if source_fingerprint(file_path) != source_stamp:
                log(f"   [Skip] {filename}: moved, changed or deleted during conversion; result discarded.")
                success = True     # nothing to retry here; temp files are cleaned up below
                return
            if replace_original and verified and not subs_only:
                # A re-encode that came out bigger isn't worth keeping in place of
                # the original (very grainy films can do this at high quality).
                new_size, old_size = muxed_temp.stat().st_size, source_stamp[0]
                if new_size >= old_size:
                    log(f"   [Size] New file is {new_size / 1e9:.1f} GB, not smaller than the original "
                        f"({old_size / 1e9:.1f} GB): keeping the original.")
                    remember_kept_original(file_path, new_size)
                    success = True
                    return
            if replace_original and verified:
                # Stage the new file next to the original first, so the
                # original is only deleted once its replacement is on that disk.
                log("   [Replace] Overwriting original file...")
                staged = replace_dest.with_name(f".{replace_dest.name}.ai_vid_tmp")
                shutil.move(str(muxed_temp), str(staged))
                try:
                    os.remove(file_path)
                except FileNotFoundError:
                    # Removed in the instant between the check above and now: drop our staged copy.
                    staged.unlink(missing_ok=True)
                    log(f"   [Skip] {filename}: deleted just before replacing; result discarded.")
                    success = True
                    return
                try:
                    os.replace(staged, replace_dest)
                except Exception as e:
                    log(f"   [CRITICAL ERROR] Replace failed ({e}). New file is at: {staged}")
                    raise
                log(f"   [Done] Replaced: {replace_dest}")
            else:
                if replace_original:
                    log("   [Replace] Not verified: original kept, new file saved to the output folder.")
                move_into_place(muxed_temp, final_output_path)
                log(f"   [Success] Saved: {final_output_path}")
            success = True

        except subprocess.CalledProcessError as e:
            log(f"   [Error] ffmpeg step failed: {e}")
        except Exception as e:
            log(f"Error occurred: {e}")
            if is_gpu_failure(e):
                # Once CUDA fails, every later file fails too: stop this process so the
                # runner can start a fresh one (clean GPU state) for the next pass.
                log("   [FATAL] GPU error: stopping this pass so a fresh process can retry.")
                _gpu_failed.set()
                _abort.set()
                kill_all_processes()
        finally:
            for p in (video_process, audio_process):
                stop_process(p)

        if not success:
            log(f"   [Failed] {filename}: nothing was written; it will be retried next run.")


def find_videos(input_path, output_folder):
    output_resolved = Path(output_folder).resolve()
    found = []
    for p in sorted(input_path.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        # Don't re-process our own output when it lives inside the input folder.
        if output_resolved in p.resolve().parents:
            continue
        found.append(p)
    return found


_whisper = {}


def load_whisper():
    """Whisper, loaded the first time a language Cohere doesn't support comes up."""
    if not _whisper:
        log(f"   [System] Loading Whisper '{MODEL_SIZE}' (for a language Cohere doesn't support)...")
        compute_type = "float16" if DEVICE == "cuda" else "int8"
        model = WhisperModel(local_model(*WHISPER_REPO), device=DEVICE, compute_type=compute_type)
        _whisper.update(model=model, pipeline=BatchedInferencePipeline(model=model))
    return _whisper["model"], _whisper["pipeline"]


def cohere_lines(audio_path, lang):
    """Lines (start, end, text, speaker) for the spoken language, timed from Cohere's word
    timings and split wherever the speaker changes (Nemotron 3 Diarization). If speaker
    detection fails, the lines are still made, just without speaker splits."""
    log(f"   [Cohere] Transcribing ({lang})...")
    words = cohere_asr.asr(audio_path, lang).get("words", [])
    cjk = lang in cohere_asr.CJK
    try:
        segs = cohere_asr.speaker_segments(audio_path)
        lines = cohere_asr.speaker_lines(words, segs, cjk)
        log(f"   [Speakers] {len({l[3] for l in lines})} voice labels; a new line at every change of speaker.")
        return lines
    except Exception as e:
        if is_gpu_failure(e):
            raise
        log(f"   [Warning] Speaker detection failed ({e}); lines made without speaker splits.")
        return [(a, b, t, 0) for a, b, t in cohere_asr.build_lines(words, cjk)]


def translate_text(lines, src, tgt):
    """opus-mt, a whole sentence at a time (see cohere_asr.translate_sentences)."""
    return cohere_asr.translate_sentences(lines, src, tgt, translate_lines)


if __name__ == "__main__":
    args = parse_arguments()
    TARGET_VMAF = args.target_vmaf

    input_paths = [Path(p) for p in args.input]
    missing = [str(p) for p in input_paths if not p.exists()]
    if missing:
        print(f"Error: Input not found: {', '.join(missing)}")
        sys.exit(1)

    print("=" * 60)
    if args.replace:
        print("[Mode] REPLACE (-r enabled)")
        print("  - Each video is encoded and checked (duration must match).")
        print("  - On success, the new .mkv is placed next to the original")
        print("    and the ORIGINAL FILE IS DELETED.")
        print("  - If the check fails, the original is kept and the new file")
        print(f"    goes to the output folder ('{args.output}').")
        print("  - Skipped if a different file already has the .mkv name.")
    else:
        print("[Mode] SAFE (no -r)")
        print("  - A new .mkv is written to the output folder,")
        print("    keeping the input's subfolder structure.")
        print(f"  - Output folder: '{args.output}'")
        print("  - The ORIGINAL FILE IS NOT TOUCHED.")
        print("  - If an output file already exists, that input is skipped.")
    if args.subs_only:
        print("[Subtitles only] Video and audio are copied, not re-encoded;")
        print("  only missing AI subtitle tracks are added.")
    if args.no_vmaf:
        if args.crf is None:
            args.crf = NO_VMAF_CRF
        print(f"[Quality] VMAF CRF search disabled; using fixed CRF {args.crf}.")
    if args.no_cohere:
        print(f"[AI] Cohere ASR disabled; using Whisper server {WHISPER_SERVER_URL} for language "
              "detection and subtitles.")
    print("=" * 60)

    # (file, the folder its output path is mirrored from)
    work, seen = [], set()
    for input_path in input_paths:
        if input_path.is_file():
            found, root = [input_path], input_path.parent
        else:
            found, root = find_videos(input_path, args.output), input_path
        for video in found:
            key = video.resolve()
            if key not in seen:
                seen.add(key)
                work.append((video, root))
    files_to_process = [video for video, _ in work]

    print(f"Found {len(files_to_process)} files to process.")
    if not files_to_process:
        sys.exit(0)

    os.makedirs(args.output, exist_ok=True)

    if args.language and args.language not in LANGUAGES:
        print(f"Error: '{args.language}' is not a language code this script knows (e.g. en, es, ja).")
        sys.exit(1)
    started_server = False if args.no_cohere else cohere_asr.start_server(print)

    jobs = min(args.jobs, len(files_to_process))
    SHOW_FFMPEG_STATS = jobs == 1
    if jobs > 1:
        print(f"Converting {jobs} files at a time.")

    pool = ThreadPoolExecutor(max_workers=jobs)
    futures = [
        pool.submit(process_video_parallel, video, input_root, args.output,
                    args.language, args.crf, args.replace, args.subs_only, args.no_cohere)
        for video, input_root in work
    ]
    try:
        for f in futures:
            f.result()
    except KeyboardInterrupt:
        print("\n\n[User Abort] Stopping...")
        # Don't start queued files; kill running encodes so the files in
        # progress fail fast and clean up their temp folders.
        _abort.set()
        pool.shutdown(wait=False, cancel_futures=True)
        kill_all_processes()
    pool.shutdown(wait=True)
    if started_server:
        cohere_asr.stop_server(print)
    if _gpu_failed.is_set():
        sys.exit(3)   # the runner sees this and starts another pass with a fresh process
