import pandas as pd 
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
import joblib 
import requests
import sys

# Ensure terminal can print special characters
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
        print("Error from Ollama embedding:", r.json())
        return []

def inference(prompt):
    print("\nThinking... (Llama 3.2 is generating your answer)")
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })
    
    response = r.json()
    if "response" in response:
        return response["response"]
    else:
        print("Error from Ollama generation:", response)
        return "I'm sorry, I couldn't generate a response."

print("Loading embeddings database...")
try:
    df = joblib.load('embeddings.joblib')
except FileNotFoundError:
    print("Error: embeddings.joblib not found.")
    sys.exit(1)

incoming_query = input("\nAsk a Question: ")
print("Searching for the best matches in your course...")

embeddings = create_embedding([incoming_query])
if not embeddings:
    print("Failed to get embedding for the question.")
    sys.exit(1)
    
question_embedding = embeddings[0] 

# Compare the question to every chunk in the database
similarities = cosine_similarity(np.vstack(df['embedding'].values), [question_embedding]).flatten()

# Get top 5 results
max_indx = similarities.argsort()[::-1][0:5]
new_df = df.iloc[max_indx] 

# Build the prompt with the correct columns (source_file, start, end, text)
prompt = f'''I am teaching web development in my Sigma web development course. Here are video subtitle chunks containing the source file name, start time in seconds, end time in seconds, and the text at that time:

{new_df[["source_file", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
"{incoming_query}"

User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course.
'''

# Save the prompt to a file (optional, good for debugging)
with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)

# Send the prompt to Llama 3.2 to get the final conversational answer
final_answer = inference(prompt)

print("\n" + "="*50)
print("🤖 Llama 3.2 says:")
print("="*50)
print(final_answer)
print("="*50 + "\n")

# Save the final response to a text file
with open("response.txt", "w", encoding="utf-8") as f:
    f.write(final_answer)
