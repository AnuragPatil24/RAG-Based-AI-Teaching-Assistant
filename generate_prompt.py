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
        print("Error from Ollama:", r.json())
        return []

print("Loading embeddings database...")
df = joblib.load('embeddings.joblib')

incoming_query = input("\nAsk a Question: ")
print("Searching for the best matches in your course...")

# Create embedding for the question
question_embedding = create_embedding([incoming_query])[0] 

# Find top 5 matches
similarities = cosine_similarity(np.vstack(df['embedding'].values), [question_embedding]).flatten()
max_indx = similarities.argsort()[::-1][0:5]

# Get the rows for the top 5 matches
new_df = df.iloc[max_indx] 

# Build the prompt for Gemini
prompt = f'''I am teaching web development in my Sigma web development course. Here are video subtitle chunks containing the source file name, start time in seconds, end time in seconds, and the text at that time:

{new_df[["source_file", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
"{incoming_query}"

User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course
'''

# Save the prompt to a text file
with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)

print("\n✅ Success! The context and instructions have been saved to 'prompt.txt'.")
print("You can now open 'prompt.txt', copy all the text, and paste it into Gemini!")
