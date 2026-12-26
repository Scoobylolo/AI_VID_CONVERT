"""Cohere Transcribe 2 (served by vLLM in Docker) for subtitles: shared by
mp4_converter.py and regen_subs.py.

  - start_server() / stop_server(): the vLLM container (models from ./models)
  - asr(): one request; with word timings by default
  - file_language(): the spoken language, from three 1-minute samples
  - build_lines(): subtitle lines from word timings
  - translate_sentences(): translate a sentence at a time and share it back over its lines
"""
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8011/v1/audio/transcriptions"
CONTAINER = "cohere-asr"
IMAGE = "vllm/vllm-openai:cohere-asr-v2"
ENGINE_TAG = "cohere-transcribe-2.0"      # stored on the subtitle tracks it makes
COHERE_LANGS = {"en", "es", "fr", "it", "pt", "de", "nl", "pl", "el", "ja", "zh", "ko", "vi", "ar"}
CJK = {"ja", "zh"}

# opus-mt models for translating into English (en<->es are listed in mp4_converter)
TO_ENGLISH_MODELS = {
    ("ja", "en"): "Helsinki-NLP/opus-mt-ja-en", ("it", "en"): "Helsinki-NLP/opus-mt-it-en",
    ("de", "en"): "Helsinki-NLP/opus-mt-de-en", ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
    ("ko", "en"): "Helsinki-NLP/opus-mt-ko-en", ("zh", "en"): "Helsinki-NLP/opus-mt-zh-en",
    ("nl", "en"): "Helsinki-NLP/opus-mt-nl-en", ("pl", "en"): "Helsinki-NLP/opus-mt-pl-en",
    ("vi", "en"): "Helsinki-NLP/opus-mt-vi-en", ("ar", "en"): "Helsinki-NLP/opus-mt-ar-en",
    ("pt", "en"): "Helsinki-NLP/opus-mt-ROMANCE-en", ("el", "en"): "Helsinki-NLP/opus-mt-grk-en",
}


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)


# ---------- server ----------

def server_up():
    try:
        return requests.get("http://127.0.0.1:8011/v1/models", timeout=3).ok
    except requests.RequestException:
        return False


def start_server(log=print):
    """Start the vLLM container unless it's already up. Returns True if this call started it."""
    if server_up():
        return False
    _run(["docker", "rm", "-f", CONTAINER])
    cmd = ["docker", "run", "-d", "--name", CONTAINER, "--gpus", "all", "--ipc", "host",
           "-p", "127.0.0.1:8011:8000", "-v", f"{HERE / 'models'}:/models:ro",
           "-e", "VLLM_USE_V2_MODEL_RUNNER=1", "-e", "VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3",
           # Cohere's sample settings stop at 66 min of audio; films are longer
           "-e", "VLLM_MAX_AUDIO_DECODE_DURATION_S=14400", "-e", "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=2000",
           "-e", "VLLM_MAX_AUDIO_DECODE_BYTES=2147483648", "-e", "HF_HUB_OFFLINE=1",
           IMAGE, "/models/cohere-transcribe-2.0-vllm", "--served-model-name", "cohere",
           "--trust-remote-code", "--max-num-seqs", "1024", "--max-num-batched-tokens", "16384",
           # leave room on the 24 GB card for the translation models (and Whisper, if needed)
           "--gpu-memory-utilization", "0.5"]
    if _run(cmd).returncode != 0:
        sys.exit("Could not start the Cohere (vLLM) container: is Docker running?")
    for _ in range(120):
        if server_up():
            log("[System] Cohere Transcribe 2 (vLLM) is ready.")
            return True
        time.sleep(2)
    sys.exit("The Cohere (vLLM) server didn't come up; see: docker logs cohere-asr")


def stop_server(log=print):
    _run(["docker", "rm", "-f", CONTAINER])
    log("[System] Cohere server stopped.")


def asr(wav, language=None, timestamps=True):
    """Transcribe a 16 kHz wav. Returns vLLM's verbose JSON ({"text", "words": [...]})."""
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
                return {"text": "", "words": []}      # e.g. a clip with no audio in it
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


# ---------- language ----------

_STOPWORDS = {k: set(v.split()) for k, v in {
    "en": "the and you to of is that it what this be have not we for are was on my me don't i'm",
    "es": "que de no la el y es en lo un por me se una los para te qué con mi está pero",
    "fr": "le de et la les je vous que pas est un une ce il qui ne tu c'est mais",
    "it": "di che non il è e un per mi ti si una ho lo cosa sono io questo ma",
    "pt": "que não de o a é e um você eu se do da em com para uma isso está",
    "de": "ich die der und nicht das ist du sie es zu ein was wir mit auf",
    "nl": "de het een en ik je niet dat is van wat op zijn we",
    "pl": "nie się to i w na że jest co z jak tak ja mnie",
}.items()}


def text_language(text):
    """Language of a transcript, from its script or its most common words (None if unsure)."""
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
    scores = {k: sum(w in sw for w in words) for k, sw in _STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 8 else None


def file_language(wav, duration, tmp, ffmpeg="ffmpeg"):
    """Spoken language of a 16 kHz wav: three 1-minute samples in Cohere's auto mode
    (named-language requests are needed for good word timings, so detect first)."""
    if duration > 240:
        texts = []
        for frac in (0.15, 0.45, 0.75):
            clip = Path(tmp) / f"langprobe_{int(frac * 100)}.wav"
            _run([ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", f"{duration * frac:.1f}", "-t", "60",
                  "-i", str(wav), str(clip)])
            texts.append(asr(clip, None, timestamps=False).get("text", ""))
        return text_language(" ".join(texts))
    return text_language(asr(wav, None, timestamps=False).get("text", ""))


# ---------- subtitle lines ----------

def build_lines(words, cjk=False):
    """Subtitle lines from timed words: a new line at a pause, at the end of a sentence
    (once the line has some length) or before it gets too long to read (~2 lines)."""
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
                # cut at the last comma past the halfway point, if there is one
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
    # On screen a moment after the last word, at least 0.8 s, never over the next line.
    for n, line in enumerate(lines):
        end = max(line[1] + 0.3, line[0] + 0.8)
        if n + 1 < len(lines):
            end = min(end, max(lines[n + 1][0] - 0.05, line[0] + 0.3))
        line[1] = end
    return [tuple(x) for x in lines if x[2]]


def translate_sentences(lines, src, tgt, translate_lines):
    """Translate whole sentences, then share each translation back over the lines the
    sentence was split across (in proportion to their length), so a sentence that runs
    over two lines isn't translated as two meaningless halves.

    translate_lines: the line translator to use, (lines, src, tgt) -> lines.
    """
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
    done = translate_lines(merged, src, tgt)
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
            out.append((line[0], line[1], " ".join(words[pos:pos + take]) or "..."))
            pos += take
    return out
