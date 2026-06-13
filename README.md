# Local RAG based teaching Assistant

![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue)
![Ollama](https://img.shields.io/badge/Powered%20by-Ollama-white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-green)

This project is an RAG-based AI assistant designed to help students or any individual search for specific topics within a course. It automatically finds the exact video and the precise timestamp where a particular topic is taught, and serves the answers through a beautiful ChatGPT-like Web UI.

Currently, this assistant is built specifically for the **first 18 tutorials** of the Sigma Web Development Course.

**Example Usage:**
Let's say a student wants to find out: *"How do I embed a YouTube video into my webpage?"*

They can simply type that into the Web UI, and the local AI model will respond with something like:
> "You're looking to embed a YouTube video into your webpage? That's actually covered in Tutorial #10: Video, Audio & Media in HTML.
> 
> In this tutorial, we'll show you how to play a video and put it inside an HTML file. The tutorial covers all the necessary steps, including embedding another website, like YouTube.
> 
> If you'd like more information on that topic, I can guide you through the process. Just head over to Tutorial #10: Video, Audio & Media in HTML, and start playing from timestamp 57.0 - that's where we get into how to play a video and put it inside an HTML file."

---

## Architecture and Workflow

The system is built on a modular, three-phase pipeline. The following diagram illustrates how raw video files are transcribed, vectorized, and utilized for Retrieval-Augmented Generation through the web interface.

```mermaid
flowchart TD
    %% Styling Classes
    classDef data fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#01579b
    classDef script fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#4a148c
    classDef model fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#1b5e20
    classDef ui fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#e65100

    subgraph Phase 1: Data Ingestion Pipeline
        A[Raw MP4 Videos]:::data -->|convert_to_mp3.py| B[Audio Files .mp3]:::data
        B -->|transcribe_all.py| C(OpenAI Whisper Model):::model
        C --> D[JSON Text Chunks]:::data
    end

    subgraph Phase 2: Vectorization Engine
        D -->|create_embeddings_gpu.py| E(BAAI / bge-m3 Model):::model
        E --> F[(Vector Database .joblib)]:::data
    end

    subgraph Phase 3: Semantic Retrieval & LLM Synthesis
        G[User Input Query]:::ui -->|app.py| H{Cosine Similarity Algorithm}:::script
        F --> H
        H -->|Top-K Matches| I[System Prompt Generator]:::script
        G --> I
        I --> J(Llama 3.2 Local LLM):::model
        J -->|Streaming Inference| K[Streamlit Web UI]:::ui
    end
```

### Phase 1: Data Ingestion & Preprocessing
* **Audio Extraction Pipeline:** The project began with downloading the first 30 MP4 videos of the course. The `convert_to_mp3.py` script utilizes the `ffmpeg` library to systematically extract the raw audio layers into the `output_mp3/` directory.
* **GPU-Accelerated Transcription:** To generate highly accurate textual data, the audio files were transcribed using the `openai-whisper` model. To bypass CPU bottlenecks, this was executed directly on a local GPU via `setup_gpu_and_run.bat` and `transcribe_all.py`. The resulting text chunks, containing precise timestamps and spoken text, are stored natively as JSON objects. *(Note: 18 files were successfully processed during this phase before a hardware interruption, providing a robust and sufficient dataset).*

### Phase 2: Vector Embedding Generation
* **High-Dimensional Encoding:** To make the raw text mathematically searchable, the `create_embeddings_gpu.py` script reads the JSON chunks and passes them through the `BAAI/bge-m3` embedding model, converting human language into dense vector representations.
* **Database Serialization:** The script compiles the textual data, video timestamps, source file names, and the generated multi-dimensional vectors into a high-performance Pandas DataFrame, serializing it locally as `embeddings.joblib`.

### Phase 3: Semantic Retrieval & LLM Synthesis
* **Graphical User Interface (GUI):** The system is served via `app.py`, a robust **Streamlit** web application. It caches the vector database in memory for near-instant retrieval and seamlessly maintains conversational chat history states.
* **Semantic Search Algorithm:** When a user submits a query, the application converts the query into a discrete vector and computes the **Cosine Similarity** against the entire `embeddings.joblib` database, isolating the Top 5 most mathematically relevant transcript chunks.
* **Context-Aware Inference:** These 5 chunks are injected into a heavily engineered System Prompt. The prompt is sent to the local `Llama 3.2` model, which synthesizes the context and **streams** the conversational answer word-by-word back to the user's browser, citing exact video names and timestamps for maximum educational utility.

---

## 📂 Alternate Scripts
If you prefer not to use the Web UI, the repository also contains command-line alternatives:
* **`rag_assistant.py`**: A fully automated CLI version of the assistant.
* **`generate_prompt.py`**: A manual tool. It searches the database and saves the context to a `prompt.txt` file, which you can copy and paste into cloud models like Gemini or ChatGPT.
* **`search.py`**: A barebones search tool that just prints out the top 5 raw transcript matches without using an AI to chat.

---

## Requirements

To run this project, you will need the following software and packages installed on your system:

### Software
- **Python 3.10+**
- **Ollama** (for running the local AI models)
- **Llama 3.2 Model** (run `ollama pull llama3.2` in your terminal)
- **BGE-M3 Model** (run `ollama pull bge-m3` in your terminal)
- **ffmpeg** (required if you are converting new MP4 videos)

### Environment Setup & Python Packages
It is highly recommended to run this in a Python virtual environment. Open your terminal in the project folder and run the following commands to set everything up from scratch:

```powershell
# 1. Create a virtual environment
python -m venv venv

# 2. Activate the virtual environment (Windows)
.\venv\Scripts\activate

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install the required Python packages
pip install pandas scikit-learn numpy joblib requests streamlit
```
*(Note: If you plan to run transcription or embedding generation scripts locally on your GPU, you will also need to install `torch`, `openai-whisper`, and `sentence-transformers`).*

---

## 🏃 Getting Started

If the database is already built, you can immediately start chatting with the Web UI:

1. Activate your virtual environment:
   ```powershell
   .\venv\Scripts\activate
   ```
2. Start the Streamlit server:
   ```powershell
   streamlit run app.py
   ```
3. Your browser will open to `http://localhost:8501`. Type your question into the chat box!

---

## Author & Acknowledgments
* **Author:** Anurag
* **Acknowledgments:** A huge thanks to **Code With Harry** for providing the amazing educational content through the Sigma Web Development Course that this AI assistant was trained on. 
* **License:** This project is open source and available under the [MIT License](LICENSE).
