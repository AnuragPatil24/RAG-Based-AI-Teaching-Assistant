import streamlit as st
import pandas as pd 
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
import joblib 
import requests
import json

# Page Config
st.set_page_config(page_title="Sigma Web Dev Assistant", page_icon="🎓", layout="centered")

@st.cache_resource
def load_data():
    try:
        return joblib.load('embeddings.joblib')
    except Exception as e:
        st.error(f"Error loading database: {e}")
        return None

def create_embedding(text):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": [text]
    })
    
    data = r.json()
    if "embeddings" in data:
        return data["embeddings"][0]
    return []

def inference_stream(prompt):
    # Sends a request to Ollama with stream=True
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": True
    }, stream=True)
    
    # Yield each word as it arrives from the local server
    for line in r.iter_lines():
        if line:
            decoded = line.decode('utf-8')
            json_obj = json.loads(decoded)
            if "response" in json_obj:
                yield json_obj["response"]

st.title("🎓 Sigma Web Dev Assistant")
st.write("Ask me anything about the first 18 tutorials of the Sigma Web Development Course!")

df = load_data()

if df is not None:
    # Initialize chat history if it doesn't exist
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display previous chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt_text := st.chat_input("Ask a question about the course..."):
        
        # 1. Display user message in chat container
        with st.chat_message("user"):
            st.markdown(prompt_text)
            
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt_text})

        # 2. Process the question in the background
        with st.spinner("🔍 Searching video transcripts..."):
            q_emb = create_embedding(prompt_text)
            
            if q_emb:
                # Find similarities
                similarities = cosine_similarity(np.vstack(df['embedding'].values), [q_emb]).flatten()
                max_indx = similarities.argsort()[::-1][0:5]
                new_df = df.iloc[max_indx] 

                # Build the prompt
                prompt = f'''I am teaching web development in my Sigma web development course. Here are video subtitle chunks containing the source file name, start time in seconds, end time in seconds, and the text at that time:

{new_df[["source_file", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
"{prompt_text}"

User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course.
'''

        # 3. Stream the response from Llama 3.2
        if q_emb:
            with st.chat_message("assistant"):
                # st.write_stream automatically handles generators and gives that "typing" effect
                response_stream = inference_stream(prompt)
                full_response = st.write_stream(response_stream)
                
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": full_response})
