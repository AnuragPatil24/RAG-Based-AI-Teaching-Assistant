import sys
import os
import json
import pandas as pd
import joblib
import torch

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

from sentence_transformers import SentenceTransformer

def main():
    print("Loading BAAI/bge-m3 model onto GPU...")
    # This automatically downloads the model from HuggingFace if it's not already cached locally
    model = SentenceTransformer("BAAI/bge-m3", device="cuda" if torch.cuda.is_available() else "cpu")

    jsons = [f for f in os.listdir("json") if f.endswith('.json')]
    my_dicts = []
    chunk_id = 0
    all_texts = []
    
    print("Reading JSON files...")
    for json_file in jsons:
        with open(f"json/{json_file}", encoding='utf-8') as f:
            content = json.load(f)
            
        if "chunks" not in content:
            continue
            
        for chunk in content['chunks']:
            text = chunk.get('text', '')
            if not text:
                continue
                
            chunk['chunk_id'] = chunk_id
            chunk['source_file'] = json_file
            
            my_dicts.append(chunk)
            all_texts.append(text)
            chunk_id += 1

    print(f"Total chunks to embed: {len(all_texts)}")
    print("Generating embeddings (this will be extremely fast on RTX 4060)...")
    
    # Generate embeddings efficiently in batches on the GPU
    # Batch size 64 is a safe bet for 8GB VRAM with bge-m3
    embeddings = model.encode(all_texts, batch_size=64, show_progress_bar=True)
    
    print("Assigning embeddings back to dictionary...")
    for i, chunk in enumerate(my_dicts):
        chunk['embedding'] = embeddings[i]

    print("Building DataFrame...")
    df = pd.DataFrame.from_records(my_dicts)
    
    print("Saving to embeddings.joblib...")
    joblib.dump(df, "embeddings.joblib")
    print("Saved successfully!")

if __name__ == "__main__":
    main()
