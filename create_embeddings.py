import sys
import time

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

import requests
import os
import json
import pandas as pd
import joblib

def create_embedding_with_retry(text_list, max_retries=5):
    url = "http://localhost:11434/api/embed"
    for attempt in range(max_retries):
        try:
            r = requests.post(url, json={
                "model": "bge-m3",
                "input": text_list
            }, timeout=120)
            
            resp_json = r.json()
            if "embeddings" in resp_json:
                return resp_json["embeddings"]
            else:
                print("Error from Ollama:", resp_json)
                
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            
        print(f"Retrying in {2 ** attempt} seconds...")
        time.sleep(2 ** attempt)
    return []

def get_embeddings_in_batches(text_list, batch_size=20):
    all_embeddings = []
    total_batches = (len(text_list) + batch_size - 1) // batch_size
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]
        print(f"  Embedding batch {i//batch_size + 1}/{total_batches} (size: {len(batch)})")
        
        embeddings = create_embedding_with_retry(batch)
        
        if not embeddings:
            return [] # Fail if a batch fails
            
        all_embeddings.extend(embeddings)
        time.sleep(1) # Small pause to let Ollama breathe
    return all_embeddings

jsons = os.listdir("json")
my_dicts = []
chunk_id = 0

for json_file in jsons:
    if not json_file.endswith('.json'):
        continue
        
    with open(f"json/{json_file}", encoding='utf-8') as f:
        content = json.load(f)
        
    if "chunks" not in content:
        continue
        
    print(f"--- Processing {json_file} ---")
    texts = [c['text'] for c in content['chunks']]
    if not texts:
        continue
        
    embeddings = get_embeddings_in_batches(texts, batch_size=20)
    
    if not embeddings:
        print(f"Failed to fully embed {json_file}, skipping.")
        continue
       
    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk['source_file'] = json_file
        chunk_id += 1
        my_dicts.append(chunk) 

print("Building DataFrame...")
df = pd.DataFrame.from_records(my_dicts)
print(df.head())

print("Saving to embeddings.joblib...")
joblib.dump(df, "embeddings.joblib")
print("Saved successfully!")
