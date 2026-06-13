import whisper
import json
import os
import glob
import warnings
import sys
import torch

# Force UTF-8 output to avoid UnicodeEncodeError on Windows
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore")

# Maximize CPU utilization by using all available logical threads
torch.set_num_threads(20)

def process_all_audio():
    print("Loading Whisper model (large-v2)...")
    model = whisper.load_model("large-v2")
    print("Model loaded successfully.")

    audio_dir = "output_mp3"
    json_dir = "json"

    # Find all mp3 files in the directory
    mp3_files = glob.glob(os.path.join(audio_dir, "*.mp3"))
    mp3_files = [f for f in mp3_files if "first_one_minute" not in os.path.basename(f)]

    total_files = len(mp3_files)
    print(f"Found {total_files} MP3 files to process.")

    for idx, audio_path in enumerate(mp3_files, 1):
        filename = os.path.basename(audio_path)
        json_filename = os.path.splitext(filename)[0] + ".json"
        json_path = os.path.join(json_dir, json_filename)

        print(f"\n[{idx}/{total_files}] Processing: {filename}")

        # Check if it was already processed
        if os.path.exists(json_path):
            print(f"  -> Skipping. JSON already exists: {json_filename}")
            continue

        try:
            # Transcribe the audio
            print("  -> Transcribing and translating...")
            result = model.transcribe(audio=audio_path,
                                      language="hi",
                                      task="translate",
                                      word_timestamps=False)

            # Build the output dictionary
            chunks = []
            full_text = ""
            for segment in result.get("segments", []):
                chunks.append({
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"]
                })
            
            full_text = result.get("text", "").strip()

            output_data = {
                "chunks": chunks,
                "full_text": full_text
            }

            # Save to JSON
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)

            print(f"  -> Success! Saved to {json_filename}")

        except Exception as e:
            print(f"  -> ERROR processing {filename}: {e}")

if __name__ == "__main__":
    process_all_audio()
