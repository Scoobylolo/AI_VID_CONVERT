import os
import subprocess
import whisper
import torch
import argparse
import sys
import shutil
import json
import tempfile
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# --- DEFAULTS ---
DEFAULT_OUTPUT = "converted_videos"
MODEL_SIZE = "large-v3"
CPU_PRESET = "8"
DEFAULT_CRF = "24"
TRANS_MODEL_NAME = "Helsinki-NLP/opus-mt-en-es"

# env: videos, Python 3.10.11

# Lazy-loaded translation model cache (only populated when an EN source is seen)
_trans_cache = {"loaded": False, "tokenizer": None, "model": None}


def get_translation_model():
    if _trans_cache["loaded"]:
        return _trans_cache["tokenizer"], _trans_cache["model"]
    print("Loading Translation Model (Helsinki-NLP opus-mt-en-es)...")
    try:
        tok = AutoTokenizer.from_pretrained(TRANS_MODEL_NAME)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(TRANS_MODEL_NAME).to(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        _trans_cache["tokenizer"] = tok
        _trans_cache["model"] = mdl
        print("   [System] Translation model loaded.")
    except Exception as e:
        print(f"Warning: Translation model failed to load. Error: {e}")
    _trans_cache["loaded"] = True
    return _trans_cache["tokenizer"], _trans_cache["model"]


def parse_arguments():
    parser = argparse.ArgumentParser(description="AI Video Dubbing & Format Converter")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to video file or folder.")
    parser.add_argument("-o", "--output", type=str, default=DEFAULT_OUTPUT, help="Output folder path.")
    parser.add_argument("-l", "--language", type=str, default=None, choices=["en", "es"], help="Force language.")
    parser.add_argument("--crf", type=str, default=DEFAULT_CRF, help="Quality (lower is better).")
    parser.add_argument("-r", "--replace", action="store_true", help="Overwrite original file on success.")
    return parser.parse_args()


def format_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def is_already_processed(file_path):
    try:
        cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_format", "-show_streams", str(file_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        data = json.loads(result.stdout)

        if "format" in data and "tags" in data["format"]:
            if data["format"]["tags"].get("comment") == "AI_PROCESSED":
                return True

        for stream in data.get("streams", []):
            if stream["codec_type"] == "video" and stream["codec_name"] == "av1":
                return True
    except Exception as e:
        print(f"   [Warning] Could not probe file: {e}")
    return False


def detect_language(model, audio_path):
    print("   [Auto-Detect] Sampling audio from 20%, 50%, and 80% marks for accuracy...")
    audio = whisper.load_audio(str(audio_path))
    total_samples = len(audio)
    target_len = 16000 * 30

    if total_samples <= target_len:
        segment = audio
    else:
        chunk_len = 16000 * 10
        p1 = int(total_samples * 0.20)
        p2 = int(total_samples * 0.50)
        p3 = int(total_samples * 0.80)
        c1 = audio[p1: min(p1 + chunk_len, total_samples)]
        c2 = audio[p2: min(p2 + chunk_len, total_samples)]
        c3 = audio[p3: min(p3 + chunk_len, total_samples)]
        segment = np.concatenate([c1, c2, c3])

    segment = whisper.pad_or_trim(segment)
    mel = whisper.log_mel_spectrogram(segment, n_mels=model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    detected_lang = max(probs, key=probs.get)
    print(f"   [Auto-Detect] Detected: {detected_lang.upper()}")
    return detected_lang


def generate_whisper_srt(model, audio_path, language, task, out_path):
    print(f"   [Whisper] Generating {task} ({language})...")
    result = model.transcribe(str(audio_path), language=language, task=task, beam_size=5, verbose=False)
    with open(out_path, "w", encoding="utf-8") as f:
        for segment in result["segments"]:
            start = format_timestamp(segment["start"])
            end = format_timestamp(segment["end"])
            text = segment["text"].strip()
            f.write(f"{segment['id'] + 1}\n{start} --> {end}\n{text}\n\n")
    return out_path


def parse_srt(path):
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    blocks = []
    for raw in content.strip().split("\n\n"):
        lines = raw.split("\n")
        if len(lines) >= 3:
            idx, timing = lines[0], lines[1]
            text = " ".join(line.strip() for line in lines[2:] if line.strip())
            blocks.append((idx, timing, text))
    return blocks


def write_srt(path, blocks):
    with open(path, "w", encoding="utf-8") as f:
        for idx, timing, text in blocks:
            f.write(f"{idx}\n{timing}\n{text}\n\n")


def translate_srt_offline(input_srt, output_srt):
    print("   [Transformer] Translating EN SRT -> ES locally (batched)...")
    tok, mdl = get_translation_model()
    if mdl is None:
        print("   [Warning] Translation model unavailable; copying source as-is.")
        shutil.copy(str(input_srt), str(output_srt))
        return output_srt

    blocks = parse_srt(input_srt)
    if not blocks:
        shutil.copy(str(input_srt), str(output_srt))
        return output_srt

    texts = [b[2] for b in blocks]
    translated = []
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(mdl.device)
        out = mdl.generate(**inputs, max_length=512, num_beams=4)
        translated.extend(tok.batch_decode(out, skip_special_tokens=True))

    new_blocks = [(b[0], b[1], t) for b, t in zip(blocks, translated)]
    write_srt(output_srt, new_blocks)
    return output_srt


def process_video_parallel(file_path, model, output_folder, forced_lang, crf, replace_original):
    filename = file_path.name

    if is_already_processed(file_path):
        print(f"   [Skip] {filename} is already AV1 or tagged as processed.")
        return

    final_output_path = Path(output_folder) / f"{file_path.stem}.mkv"
    if not replace_original and final_output_path.exists():
        print(f"Skipping {filename} (Already exists in output folder)")
        return

    print(f"\n=== Processing: {filename} ===")

    with tempfile.TemporaryDirectory(prefix="ai_vid_") as tmpdir_str:
        tmp = Path(tmpdir_str)
        audio_temp_for_ai = tmp / "audio_mono.wav"
        video_temp = tmp / "video.mkv"
        audio_opus_temp = tmp / "audio.mka"
        eng_srt_path = None
        spa_srt_path = None

        video_process = None
        audio_process = None
        success = False

        try:
            # 1. EXTRACT AUDIO FOR AI
            print("   [Step 1] Extracting audio for AI analysis...")
            extract_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-err_detect", "ignore_err",
                "-i", str(file_path),
                "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                str(audio_temp_for_ai),
            ]
            subprocess.run(extract_cmd, check=True)

            print("   [Step 2] Launching Parallel Tasks:")

            # Task A: video
            video_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-stats",
                "-err_detect", "ignore_err",
                "-fflags", "+genpts+discardcorrupt", "-ignore_unknown",
                "-i", str(file_path),
                "-map", "0:v",
                "-c:v", "libsvtav1", "-preset", CPU_PRESET, "-crf", crf,
                "-an",
                str(video_temp),
            ]
            video_process = subprocess.Popen(video_cmd)

            # Task B: audio
            audio_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-err_detect", "ignore_err",
                "-i", str(file_path),
                "-vn", "-c:a", "libopus", "-b:a", "128k",
                str(audio_opus_temp),
            ]
            audio_process = subprocess.Popen(audio_cmd)

            # Task C: AI subtitles
            if forced_lang:
                print(f"   [Config] Language forced to: {forced_lang.upper()}")
                lang = forced_lang
            else:
                lang = detect_language(model, audio_temp_for_ai)

            if lang == "en":
                eng_srt_path = tmp / "eng.srt"
                generate_whisper_srt(model, audio_temp_for_ai, "en", "transcribe", eng_srt_path)
                spa_srt_path = tmp / "spa.srt"
                translate_srt_offline(eng_srt_path, spa_srt_path)
            elif lang == "es":
                spa_srt_path = tmp / "spa.srt"
                generate_whisper_srt(model, audio_temp_for_ai, "es", "transcribe", spa_srt_path)
                eng_srt_path = tmp / "eng.srt"
                generate_whisper_srt(model, audio_temp_for_ai, "es", "translate", eng_srt_path)
            else:
                print(f"   [Info] Detected {lang.upper()}. Transcribing in source language only.")
                eng_srt_path = tmp / "src.srt"
                generate_whisper_srt(model, audio_temp_for_ai, lang, "transcribe", eng_srt_path)

            print("   [AI Task] Completed. Waiting for Video/Audio encoding to finish...")

            video_rc = video_process.wait()
            audio_rc = audio_process.wait()
            if video_rc != 0:
                raise RuntimeError(f"Video encoding failed (exit code {video_rc})")
            if audio_rc != 0:
                raise RuntimeError(f"Audio encoding failed (exit code {audio_rc})")

            print("   [Encoding] All streams ready.")

            # 3. MUX
            print("   [Step 3] Muxing final MKV...")
            mux_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(video_temp),
                "-i", str(audio_opus_temp),
            ]
            map_args = [["-map", "0:v"], ["-map", "1:a"]]
            sub_options = []
            stream_idx = 2
            sub_idx = 0

            if eng_srt_path and Path(eng_srt_path).exists():
                mux_cmd += ["-i", str(eng_srt_path)]
                map_args.append(["-map", str(stream_idx)])
                sub_options += [f"-c:s:{sub_idx}", "srt", f"-metadata:s:s:{sub_idx}", "language=eng"]
                stream_idx += 1
                sub_idx += 1

            if spa_srt_path and Path(spa_srt_path).exists():
                mux_cmd += ["-i", str(spa_srt_path)]
                map_args.append(["-map", str(stream_idx)])
                sub_options += [f"-c:s:{sub_idx}", "srt", f"-metadata:s:s:{sub_idx}", "language=spa"]
                stream_idx += 1
                sub_idx += 1

            for m in map_args:
                mux_cmd += m

            mux_cmd += ["-c:v", "copy", "-c:a", "copy"]
            mux_cmd += sub_options
            mux_cmd += ["-metadata", "comment=AI_PROCESSED", str(final_output_path)]

            subprocess.run(mux_cmd, check=True)

            if final_output_path.exists() and final_output_path.stat().st_size > 0:
                print("   [Success] Intermediate file created.")
                success = True
            else:
                print("   [Error] Muxing produced no output.")

        except subprocess.CalledProcessError as e:
            print(f"   [Error] ffmpeg step failed: {e}")
        except Exception as e:
            print(f"Error occurred: {e}")
        finally:
            for p in (video_process, audio_process):
                if p is not None and p.poll() is None:
                    p.kill()

        # --- REPLACE LOGIC ---
        if success and replace_original:
            try:
                print("   [Replace] Overwriting original file...")
                final_dest = file_path.with_suffix(".mkv")
                if final_dest.resolve() == file_path.resolve():
                    temp_swap = final_dest.with_suffix(".mkv.tmp")
                    shutil.move(str(final_output_path), str(temp_swap))
                    os.remove(file_path)
                    shutil.move(str(temp_swap), str(final_dest))
                else:
                    os.remove(file_path)
                    shutil.move(str(final_output_path), str(final_dest))
                print(f"   [Done] Replaced: {final_dest}")
            except Exception as e:
                print(f"   [CRITICAL ERROR] Replace failed ({e}). New file saved at: {final_output_path}")


if __name__ == "__main__":
    args = parse_arguments()
    os.makedirs(args.output, exist_ok=True)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input '{args.input}' not found.")
        sys.exit(1)

    print("=" * 60)
    if args.replace:
        print("[Mode] REPLACE (-r enabled)")
        print("  - A new .mkv is encoded into the output folder first.")
        print("  - On success, the ORIGINAL FILE IS DELETED.")
        print("  - The new .mkv is then moved next to where the original")
        print("    lived, using the same name with an .mkv extension.")
        print(f"  - Output folder ('{args.output}') is used as scratch only.")
    else:
        print("[Mode] SAFE (no -r)")
        print("  - A new .mkv is written to the output folder.")
        print(f"  - Output folder: '{args.output}'")
        print("  - The ORIGINAL FILE IS NOT TOUCHED.")
        print("  - If an output file already exists, that input is skipped.")
    print("=" * 60)

    print(f"Loading Whisper '{MODEL_SIZE}' model...")
    model = whisper.load_model(MODEL_SIZE, device="cuda" if torch.cuda.is_available() else "cpu")

    files_to_process = []
    if input_path.is_file():
        files_to_process.append(input_path)
    elif input_path.is_dir():
        for ext in ["*.mp4", "*.mkv", "*.avi", "*.mov"]:
            files_to_process.extend(input_path.rglob(ext))

    print(f"Found {len(files_to_process)} files to process.")
    try:
        for video in files_to_process:
            process_video_parallel(video, model, args.output, args.language, args.crf, args.replace)
    except KeyboardInterrupt:
        print("\n\n[User Abort] Stopping...")
    finally:
        os.system("stty sane")
        print("\n[System] Terminal reset complete.")
