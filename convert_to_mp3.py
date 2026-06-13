import os
import sys
import subprocess
import re
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def convert_to_mp3(input_dir=".", output_dir="output_mp3"):
    # Create the output folder if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output folder created/verified at: {os.path.abspath(output_dir)}")
    
    # Supported input formats
    extensions = ['.mp4', '.m4a']
    
    # Track base names to avoid duplicates (e.g., if both video.mp4 and video.m4a exist)
    processed_basenames = set()
    
    # List all files in the current directory
    for file_name in os.listdir(input_dir):
        file_path = Path(input_dir) / file_name
        
        # Check if it is a file and ends with a supported extension
        if file_path.is_file() and file_path.suffix.lower() in extensions:
            # Remove suffixes like .f140 or .f400 to get the real base name
            base_name = re.sub(r'\.f\d+$', '', file_path.stem)
            
            # Check if we already processed a file with this base name
            if base_name in processed_basenames:
                print(f"Skipping duplicate input format: {file_name}")
                continue
                
            output_file = Path(output_dir) / f"{base_name}.mp3"
            
            # Skip if the mp3 already exists in the output directory
            if output_file.exists():
                print(f"Skipping as output already exists: {output_file.name}")
                processed_basenames.add(base_name)
                continue
            
            print(f"Converting {file_name} to mp3...")
            
            # Construct the ffmpeg command:
            # -i input_file : specify input
            # -vn : disable video recording (extract audio only)
            # -acodec libmp3lame : specify mp3 encoding
            # -q:a 2 : high quality variable bitrate
            command = [
                "ffmpeg",
                "-i", str(file_path),
                "-vn",
                "-acodec", "libmp3lame",
                "-q:a", "2",
                str(output_file)
            ]
            
            try:
                # Run ffmpeg command
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f"Successfully created: {output_file.name}")
                processed_basenames.add(base_name)
            except subprocess.CalledProcessError as e:
                print(f"Error converting {file_name}: {e}")
            except FileNotFoundError:
                print("Error: ffmpeg is not installed or not added to your system's PATH.")
                break

if __name__ == "__main__":
    # You can change the input and output directories here if needed
    convert_to_mp3(input_dir="downloads", output_dir="output_mp3")
