import json

# Load the previously transcribed result
with open("first_one_minute_output.json", "r", encoding="utf-8") as f:
    result = json.load(f)

# Extract only the required information (start, end, text) from each segment
chunks = []
for segment in result["segments"]:
    chunks.append({"start": segment["start"], "end": segment["end"], "text": segment["text"]})

# Save the simplified chunks to a new JSON file
with open("first_one_minute_output_chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print("Chunks successfully extracted and saved to first_one_minute_output_chunks.json")
