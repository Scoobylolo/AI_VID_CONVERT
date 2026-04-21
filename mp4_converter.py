import os
import subprocess
import whisper
import torch
import argparse
import sys
import shutil
import json
import numpy as np  # Added for array slicing
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# --- DEFAULTS ---
DEFAULT_OUTPUT = "converted_videos"
MODEL_SIZE = "large-v3"   
CPU_PRESET = "8"          
DEFAULT_CRF = "24"      

#env envrionment is called videos
#our python version is Python 3.10.11

# --- GLOBAL MODEL LOADER ---
print("Loading Translation Model (Helsinki-NLP)...")
try:
    TRANS_MODEL_NAME = "Helsinki-NLP/opus-mt-en-es"
    trans_tokenizer = AutoTokenizer.from_pretrained(TRANS_MODEL_NAME)
    trans_model = AutoModelForSeq2SeqLM.from_pretrained(TRANS_MODEL_NAME).to("cuda" if torch.cuda.is_available() else "cpu")
    print("   [System] Translation model loaded successfully.")
except Exception as e:
    print(f"Warning: GPU Translation model failed to load. Error: {e}")
    trans_model = None

def parse_arguments():
    parser = argparse.ArgumentParser(description="AI Video Dubbing & Format Converter")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to video file or folder.")
    parser.add_argument("-o", "--output", type=str, default=DEFAULT_OUTPUT, help="Output folder path.")
    parser.add_argument("-l", "--language", type=str, default=None, choices=["en", "es"], help="Force language.")
    parser.add_argument("--crf", type=str, default=DEFAULT_CRF, help="Quality (Lower is better).")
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
            "-show_format", "-show_streams", str(file_path)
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

# --- IMPROVED LANGUAGE DETECTION ---
def detect_language(model, audio_path):
    print("   [Auto-Detect] Sampling audio from 20%, 50%, and 80% marks for accuracy...")
    
    # Load the whole audio file (It's already a temp WAV, so this is fast enough)
    audio = whisper.load_audio(audio_path)
    total_samples = len(audio)
    
    # Target: 30 seconds of audio (16,000 Hz * 30)
    target_len = 16000 * 30
    
    if total_samples <= target_len:
        # If file is short, just use the whole thing
        segment = audio
    else:
        # Take 10 seconds from 20%, 50%, and 80%
        chunk_len = 16000 * 10 
        
        p1 = int(total_samples * 0.20)
        p2 = int(total_samples * 0.50)
        p3 = int(total_samples * 0.80)
        
        # Extract chunks (handle edge cases where file ends)
        c1 = audio[p1 : min(p1 + chunk_len, total_samples)]
        c2 = audio[p2 : min(p2 + chunk_len, total_samples)]
        c3 = audio[p3 : min(p3 + chunk_len, total_samples)]
        
        # Stitch them together
        segment = np.concatenate([c1, c2, c3])

    # Pad/Trim to exactly 30s for the model
    segment = whisper.pad_or_trim(segment)
    
    # Generate Mel Spectrogram
    mel = whisper.log_mel_spectrogram(segment, n_mels=model.dims.n_mels).to(model.device)
    
    # Detect
    _, probs = model.detect_language(mel)
    detected_lang = max(probs, key=probs.get)
    
    print(f"   [Auto-Detect] Detected: {detected_lang.upper()}")
    return detected_lang

def generate_whisper_srt(model, audio_path, language, task):
    print(f"   [Whisper] Generating {task} ({language})...")
    result = model.transcribe(audio_path, language=language, task=task, beam_size=5, verbose=False)
    srt_filename = f"temp_{language}_{task}.srt"
    with open(srt_filename, "w", encoding="utf-8") as f:
        for segment in result["segments"]:
            start = format_timestamp(segment["start"])
            end = format_timestamp(segment["end"])
            text = segment["text"].strip()
            f.write(f"{segment['id'] + 1}\n{start} --> {end}\n{text}\n\n")
    return srt_filename

def translate_srt_offline(input_srt):
    print(f"   [Transformer] Translating English SRT to Spanish locally...")
    output_srt = "temp_es_translated.srt"
    with open(input_srt, "r", encoding="utf-8") as fin, open(output_srt, "w", encoding="utf-8") as fout:
        lines = fin.readlines()
        for line in lines:
            clean_line = line.strip()
            if "-->" in clean_line or clean_line.isdigit() or clean_line == "":
                fout.write(line)
            else:
                try:
                    if trans_model:
                        inputs = trans_tokenizer(clean_line, return_tensors="pt", padding=True).to(trans_model.device)
                        translated_tokens = trans_model.generate(**inputs, max_length=512)
                        translated_text = trans_tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
                        fout.write(translated_text + "\n")
                    else:
                        fout.write(line + "\n")
                except Exception:
                    fout.write(line)
    return output_srt

def process_video_parallel(file_path, model, output_folder, forced_lang, crf, replace_original):
    filename = file_path.name
    
    if is_already_processed(file_path):
        print(f"   [Skip] {filename} is already AV1 or tagged as processed.")
        return

    temp_output_path = Path(output_folder) / f"{file_path.stem}.mkv"
    if not replace_original and temp_output_path.exists():
        print(f"Skipping {filename} (Already exists in output folder)")
        return

    print(f"\n=== Processing: {filename} ===")
    
    audio_temp_for_ai = "temp_audio_mono.wav"
    video_temp = "temp_video.mkv"
    audio_opus_temp = "temp_audio.mka"
    
    success = False

    try:
        # 1. EXTRACT RAW AUDIO FOR AI
        print("   [Step 1] Extracting audio for AI analysis...")
        subprocess.run(f'ffmpeg -y -hide_banner -loglevel error -err_detect ignore_err -i "{file_path}" -vn -acodec pcm_s16le -ar 16000 -ac 1 {audio_temp_for_ai}', shell=True)

        print("   [Step 2] Launching Parallel Tasks:")
        
        # Task A: Video
        video_cmd = (
            f'ffmpeg -y -hide_banner -loglevel error -stats '
            f'-err_detect ignore_err -fflags +genpts+discardcorrupt -ignore_unknown '
            f'-i "{file_path}" '
            f'-map 0:v -c:v libsvtav1 -preset {CPU_PRESET} -crf {crf} -an '
            f'"{video_temp}"'
        )
        video_process = subprocess.Popen(video_cmd, shell=True)

        # Task B: Audio
        audio_cmd = (
            f'ffmpeg -y -hide_banner -loglevel error -err_detect ignore_err '
            f'-i "{file_path}" '
            f'-vn -c:a libopus -b:a 128k '
            f'"{audio_opus_temp}"'
        )
        audio_process = subprocess.Popen(audio_cmd, shell=True)

        # Task C: AI Subtitles (Language Logic)
        eng_srt_path = None
        spa_srt_path = None
        
        if forced_lang:
            print(f"   [Config] Language forced to: {forced_lang.upper()}")
            lang = forced_lang
        else:
            lang = detect_language(model, audio_temp_for_ai)
        
        if lang == "en":
            eng_srt_path = generate_whisper_srt(model, audio_temp_for_ai, language="en", task="transcribe")
            spa_srt_path = translate_srt_offline(eng_srt_path)
        elif lang == "es":
            spa_srt_path = generate_whisper_srt(model, audio_temp_for_ai, language="es", task="transcribe")
            eng_srt_path = generate_whisper_srt(model, audio_temp_for_ai, language="es", task="translate")
        else:
            # Fallback for other languages (e.g. French movie -> Transcribe French)
            print(f"   [Info] Detected {lang.upper()}. Transcribing original language.")
            eng_srt_path = generate_whisper_srt(model, audio_temp_for_ai, language=lang, task="transcribe")
            
        print("   [AI Task] Completed. Waiting for Video/Audio encoding to finish...")

        video_process.wait()
        audio_process.wait()
        print("   [Encoding] All streams ready.")

        # 4. FINAL MUX
        print("   [Step 3] Muxing final MKV...")
        
        input_args = [f'-i "{video_temp}"', f'-i "{audio_opus_temp}"']
        map_args = ["-map 0:v", "-map 1:a"]
        metadata_args = ["-metadata comment='AI_PROCESSED'"]
        
        curr_input = 2
        curr_sub = 0
        
        if eng_srt_path:
            input_args.append(f'-i "{eng_srt_path}"')
            map_args.append(f'-map {curr_input}')
            metadata_args.append(f'-c:s:{curr_sub} srt -metadata:s:s:{curr_sub} language=eng')
            curr_input += 1
            curr_sub += 1
            
        if spa_srt_path:
            input_args.append(f'-i "{spa_srt_path}"')
            map_args.append(f'-map {curr_input}')
            metadata_args.append(f'-c:s:{curr_sub} srt -metadata:s:s:{curr_sub} language=spa')
            curr_input += 1
            curr_sub += 1

        mux_cmd = (
            f'ffmpeg -y -hide_banner -loglevel error '
            f'{" ".join(input_args)} '
            f'{" ".join(map_args)} '
            f'-c:v copy -c:a copy -c:s srt '
            f'{" ".join(metadata_args)} '
            f'"{temp_output_path}"'
        )
        result = subprocess.run(mux_cmd, shell=True)
        
        if result.returncode == 0 and temp_output_path.exists() and temp_output_path.stat().st_size > 0:
            print(f"   [Success] Intermediate file created.")
            success = True
        else:
            print("   [Error] Muxing failed.")

    except Exception as e:
        print(f"Error occurred: {e}")
        if 'video_process' in locals(): video_process.kill()
        if 'audio_process' in locals(): audio_process.kill()

    finally:
        for f in [audio_temp_for_ai, video_temp, audio_opus_temp, eng_srt_path, spa_srt_path]:
            if f and os.path.exists(f): 
                os.remove(f)

    # --- REPLACE LOGIC ---
    if success and replace_original:
        try:
            print(f"   [Replace] Overwriting original file...")
            final_dest = file_path.with_suffix(".mkv")
            if final_dest.resolve() == file_path.resolve():
                temp_swap = final_dest.with_suffix(".mkv.tmp")
                shutil.move(str(temp_output_path), str(temp_swap))
                os.remove(file_path)
                shutil.move(str(temp_swap), str(final_dest))
            else:
                os.remove(file_path)
                shutil.move(str(temp_output_path), str(final_dest))
            print(f"   [Done] Replaced: {final_dest}")
        except Exception as e:
            print(f"   [CRITICAL ERROR] Replace failed. New file saved at: {temp_output_path}")

if __name__ == "__main__":
    args = parse_arguments()
    os.makedirs(args.output, exist_ok=True)
    
    print(f"Loading Whisper '{MODEL_SIZE}' model...")
    model = whisper.load_model(MODEL_SIZE, device="cuda" if torch.cuda.is_available() else "cpu") 
    
    input_path = Path(args.input)
    files_to_process = []
    
    if input_path.is_file():
        files_to_process.append(input_path)
    elif input_path.is_dir():
        for ext in ["*.mp4", "*.mkv", "*.avi", "*.mov"]:
            files_to_process.extend(input_path.rglob(ext))
    else:
        print(f"Error: Input '{args.input}' not found.")
        sys.exit(1)

    print(f"Found {len(files_to_process)} files to process.")
    try:
        for video in files_to_process:
            process_video_parallel(video, model, args.output, args.language, args.crf, args.replace)
    except KeyboardInterrupt:
        print("\n\n[User Abort] Stopping...")
    finally:
        os.system("stty sane")
        print("\n[System] Terminal reset complete.")

        