import pandas as pd 
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
import joblib 
import requests
import sys

# Ensure terminal can print special characters (like the | in your filenames)
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    
    if "embeddings" in r.json():
        return r.json()["embeddings"]
    else:
        print("Error from Ollama:", r.json())
        return []

print("Loading embeddings database...")
try:
    df = joblib.load('embeddings.joblib')
except FileNotFoundError:
    print("Error: embeddings.joblib not found.")
    sys.exit(1)

incoming_query = input("\nAsk a Question: ")
print("\nSearching for the best matches...")

embeddings = create_embedding([incoming_query])
if not embeddings:
    print("Failed to get embedding for the question.")
    sys.exit(1)
    
question_embedding = embeddings[0] 

# Compare the question to every chunk in the database
similarities = cosine_similarity(np.vstack(df['embedding'].values), [question_embedding]).flatten()

# Get top 5 results (instead of 30)
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]

print(f"\n--- Top {top_results} Results ---\n")

for pos_idx in max_indx:
    item = df.iloc[pos_idx]
    score = similarities[pos_idx]
    
    # We use .get() so it doesn't crash if a column is missing
    source = item.get("source_file", "Unknown Source")
    start = item.get("start", 0.0)
    end = item.get("end", 0.0)
    text = item.get("text", "")
    
    print(f"Source: {source}")
    print(f"Timestamp: {start}s - {end}s")
    print(f"Similarity Score: {score:.4f}")
    print(f"Text: {text}")
    print("-" * 50)
