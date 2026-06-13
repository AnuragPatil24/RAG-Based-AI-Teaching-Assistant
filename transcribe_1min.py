import whisper
import json
import warnings
warnings.filterwarnings("ignore")

model = whisper.load_model("large-v2")

result = model.transcribe(audio="output_mp3/first_one_minute.mp3",
                          language="hi",
                          task="translate",
                          word_timestamps=False)

print(result["text"])
with open("first_one_minute_output.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
