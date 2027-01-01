"""Cohere Transcribe 2 (served by vLLM in Docker) for subtitles: shared by
mp4_converter.py and regen_subs.py.

  - start_server() / stop_server(): the vLLM container (models from ./models)
  - asr(): one request; with word timings by default
  - file_language(): the spoken language, from three 1-minute samples
  - build_lines(): subtitle lines from word timings
  - translate_sentences(): translate a sentence at a time and share it back over its lines
  - speaker_segments() / speaker_lines() / dash_pairs() / apply_dashes(): who is speaking
    (Nemotron 3 Diarization), so a line never mixes two speakers and quick exchanges get
    the usual "- line / - line" layout
"""
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
# 8011 belongs to lingua-speech-proxy (Lingua's TTS on localhost), so Cohere uses 8012.
PORT = 8012
URL = f"http://127.0.0.1:{PORT}/v1/audio/transcriptions"
CONTAINER = "cohere-asr"
IMAGE = "vllm/vllm-openai:cohere-asr-v2"
ENGINE_TAG = "cohere-transcribe-2.0+speakers"   # stored on the subtitle tracks it makes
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
        return requests.get(f"http://127.0.0.1:{PORT}/v1/models", timeout=3).ok
    except requests.RequestException:
        return False


def start_server(log=print):
    """Start the vLLM container unless it's already up. Returns True if this call started it."""
    if server_up():
        return False
    _run(["docker", "rm", "-f", CONTAINER])
    cmd = ["docker", "run", "-d", "--name", CONTAINER, "--gpus", "all", "--ipc", "host",
           "-p", f"127.0.0.1:{PORT}:8000", "-v", f"{HERE / 'models'}:/models:ro",
           "-e", "VLLM_USE_V2_MODEL_RUNNER=1", "-e", "VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3",
           # Cohere's sample settings stop at 66 min of audio; films are longer (up to 8 h here: the LOTR extended editions run 4.4 h)
           "-e", "VLLM_MAX_AUDIO_DECODE_DURATION_S=28800", "-e", "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=4000",
           "-e", "VLLM_MAX_AUDIO_DECODE_BYTES=4294967296", "-e", "HF_HUB_OFFLINE=1",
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
    """Language of a transcript, from the script most of its letters are in, then from its
    most common words (None if unsure). Proportions, not counts: a few Japanese characters
    in an English sample (sung gibberish, a sign read aloud) mustn't make it Japanese."""
    letters = re.findall(r"\w", text)
    if not letters:
        return None
    share = lambda pattern: len(re.findall(pattern, text)) / len(letters)
    kana, hangul, han = share(r"[\u3040-\u30ff]"), share(r"[\uac00-\ud7af]"), share(r"[\u4e00-\u9fff]")
    if kana + han > 0.5:
        return "ja" if kana > 0.05 else "zh"
    if hangul > 0.5:
        return "ko"
    if share(r"[\u0600-\u06ff]") > 0.5:
        return "ar"
    if share(r"[\u0370-\u03ff]") > 0.5:
        return "el"
    if share(r"[ơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđ]") > 0.03:
        return "vi"
    words = re.findall(r"[a-zà-ÿ']+", text.lower())
    scores = {k: sum(w in sw for w in words) for k, sw in _STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 8 else None


def file_language(wav, duration, tmp, ffmpeg="ffmpeg"):
    """Spoken language of a 16 kHz wav: seven 45-second samples spread over the film, each
    transcribed in Cohere's auto mode and identified on its own; the majority wins. (Named-
    language requests are needed for good word timings, so detect first.) Many samples, so a
    few scenes in another language, or Minion-style gibberish, can't outvote the rest."""
    if duration > 240:
        votes = []
        for k in range(7):
            frac = 0.10 + k * (0.80 / 6)
            clip = Path(tmp) / f"langprobe_{k}.wav"
            _run([ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", f"{duration * frac:.1f}", "-t", "45",
                  "-i", str(wav), str(clip)])
            lang = text_language(asr(clip, None, timestamps=False).get("text", ""))
            if lang:
                votes.append(lang)
        if not votes:
            return None
        best = max(set(votes), key=votes.count)
        # a clear plurality, not a coin toss
        return best if votes.count(best) >= max(2, len(votes) // 2) else None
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
    for n, line in enumerate(lines):
        cur.append(line)
        next_speaker_differs = len(line) > 3 and n + 1 < len(lines) and lines[n + 1][3] != line[3]
        if re.search(r"[.!?…。！？]$", line[2].strip()) or len(cur) >= 4 or next_speaker_differs:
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
            out.append((g[0][0], g[0][1], text) + tuple(g[0][3:]))
            continue
        words = text.split()
        weights = [max(1, len(l[2])) for l in g]
        total, pos = sum(weights), 0
        for n, (line, w) in enumerate(zip(g, weights)):
            take = len(words) - pos if n == len(g) - 1 else max(1, round(len(words) * w / total))
            out.append((line[0], line[1], " ".join(words[pos:pos + take]) or "...") + tuple(line[3:]))
            pos += take
    return out


# ---------- speakers (Nemotron 3 Diarization) ----------

DIAR_REPO = "nvidia/Nemotron-3-Diarization"
DIAR_DIR = HERE / "models" / "Nemotron-3-Diarization"
DIAR_WINDOW_S = 600          # diarize in 10-minute windows: up to 8 voices per window
_diar = {}
_diar_lock = threading.Lock()


def speaker_segments(wav):
    """[{"Start", "End", "Speaker"}] for a 16 kHz mono wav. Speaker labels are only
    compared with their neighbours (a change of speaker starts a new line), so each
    window has its own labels."""
    import soundfile as sf
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    with _diar_lock:
        if not _diar:
            if not (DIAR_DIR.is_dir() and any(DIAR_DIR.glob("*.safetensors"))):
                from huggingface_hub import snapshot_download
                snapshot_download(DIAR_REPO, local_dir=str(DIAR_DIR),
                                  allow_patterns=["*.json", "model.safetensors", "README.md"])
            _diar["proc"] = AutoProcessor.from_pretrained(DIAR_DIR)
            _diar["model"] = AutoModelForAudioFrameClassification.from_pretrained(
                DIAR_DIR, device_map="cuda", dtype=torch.bfloat16)
        proc, model = _diar["proc"], _diar["model"]
        audio = sf.read(str(wav), dtype="float32")[0]
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        sr, step, segs = 16000, DIAR_WINDOW_S * 16000, []
        for w, start in enumerate(range(0, len(audio), step)):
            chunk = audio[start:start + step]
            if len(chunk) < sr:
                continue
            inputs = proc(chunk, sampling_rate=sr).to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                logits = model(**inputs).logits
            for x in proc.extract_speaker_dict(logits, inputs.attention_mask)[0]:
                segs.append({"Start": x["Start"] + start / sr, "End": x["End"] + start / sr,
                             "Speaker": f"{w}:{x['Speaker']}"})
        torch.cuda.empty_cache()
    return segs


def _label_words(words, segs, min_seg=0.3):
    """Each word gets the speaker it overlaps most; blips under 0.3 s are ignored; words
    nobody was heard on go to the nearest labelled word (the next one after a pause)."""
    segs = [x for x in segs if x["End"] - x["Start"] >= min_seg]
    for w in words:
        best, overlap = None, 0.0
        for x in segs:
            o = min(w["end"], x["End"]) - max(w["start"], x["Start"])
            if o > overlap:
                best, overlap = x["Speaker"], o
        w["spk"] = best
    labelled = [i for i, w in enumerate(words) if w["spk"] is not None]
    if not labelled:
        for w in words:
            w["spk"] = 0
        return words
    targets = {}
    for i, w in enumerate(words):
        if w["spk"] is not None:
            continue
        prev = max((j for j in labelled if j < i), default=None)
        nxt = min((j for j in labelled if j > i), default=None)
        d_prev = w["start"] - words[prev]["end"] if prev is not None else 1e9
        d_next = words[nxt]["start"] - w["end"] if nxt is not None else 1e9
        gap_back = w["start"] - words[i - 1]["end"] if i else 1e9
        targets[i] = nxt if nxt is not None and (d_next <= d_prev or gap_back >= 0.3) else prev
    for i, j in targets.items():
        words[i]["spk"] = words[j]["spk"]
    return words


def _runs(words):
    runs, cur = [], []
    for w in words:
        if cur and w["spk"] != cur[-1]["spk"]:
            runs.append(cur)
            cur = []
        cur.append(w)
    if cur:
        runs.append(cur)
    return runs


def _boundary_score(words, j):
    gap = words[j]["start"] - words[j - 1]["end"]
    last = words[j - 1]["word"].strip()[-1:]
    return gap + (0.5 if last in ".?!…。！？" else 0.1 if last in ",;:、，" else 0.0)


def _snap_changes(words, max_back=2.5):
    """Move each change of speaker to the best boundary (biggest pause, sentence end) in
    the 2.5 s before it: the model often switches a word or two late."""
    for i in range(1, len(words)):
        if words[i]["spk"] == words[i - 1]["spk"]:
            continue
        best, best_score = i, _boundary_score(words, i)
        j = i - 1
        while j > 0 and words[i]["start"] - words[j]["start"] <= max_back and words[j - 1]["spk"] == words[i - 1]["spk"]:
            score = _boundary_score(words, j)
            if score > best_score + 0.05:
                best, best_score = j, score
            j -= 1
        for k in range(best, i):
            words[k]["spk"] = words[i]["spk"]
    return words


def _smooth(words, min_words=3, min_secs=1.0):
    """Very short speaker runs are blips: they take the speaker around them, unless they're
    a real short turn ("Thanks." after a pause)."""
    changed = True
    while changed:
        changed = False
        runs = _runs(words)
        for i, r in enumerate(runs):
            if len(runs) > 1 and (len(r) < min_words or r[-1]["end"] - r[0]["start"] < min_secs):
                pause_before = i > 0 and r[0]["start"] - runs[i - 1][-1]["end"] > 0.4
                if pause_before and r[-1]["word"].strip()[-1:] in ".?!…。！？":
                    continue
                target = runs[i - 1][-1]["spk"] if i > 0 else runs[i + 1][0]["spk"]
                for w in r:
                    w["spk"] = target
                changed = True
                break
    return words


def speaker_lines(words, segs, cjk=False):
    """Lines (start, end, text, speaker): like build_lines, but a change of speaker always
    starts a new line."""
    words = _smooth(_snap_changes(_label_words([dict(w) for w in words if w["word"].strip()], segs)))
    lines = []
    for r in _runs(words):
        lines += [(a, b, t, r[0]["spk"]) for a, b, t in build_lines(r, cjk)]
    return sorted(lines, key=lambda l: l[0])


def dash_pairs(lines, cjk=False):
    """Indices (i, i+1) of quick two-speaker exchanges to show as one '- a / - b' subtitle."""
    short = 16 if cjk else 40
    pairs, i = [], 0
    while i + 1 < len(lines):
        a, b = lines[i], lines[i + 1]
        if (len(a) > 3 and a[3] != b[3] and len(a[2]) <= short and len(b[2]) <= short
                and b[0] - a[1] < 0.6 and b[1] - a[0] <= 4.5):
            pairs.append(i)
            i += 2
        else:
            i += 1
    return pairs


def apply_dashes(lines, pairs):
    """Plain (start, end, text) subtitles, with each pair joined as '- a\\n- b'."""
    pairs, out, i = set(pairs), [], 0
    while i < len(lines):
        if i in pairs and i + 1 < len(lines):
            a, b = lines[i], lines[i + 1]
            out.append([a[0], b[1], f"- {a[2]}\n- {b[2]}"])
            i += 2
        else:
            out.append(list(lines[i][:3]))
            i += 1
    for n in range(len(out) - 1):            # never overlap the next subtitle
        out[n][1] = min(out[n][1], max(out[n + 1][0] - 0.05, out[n][0] + 0.3))
    return [tuple(x) for x in out]
