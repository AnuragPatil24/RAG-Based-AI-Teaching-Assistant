@echo off
echo Setting up Python 3.10 Virtual Environment for GPU Acceleration...
"C:\Users\anura\AppData\Local\Programs\Python\Python310\python.exe" -m venv venv

echo Activating Virtual Environment...
call venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing PyTorch with CUDA 12.1...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo Installing OpenAI Whisper...
pip install openai-whisper

echo Launching Batch Transcription on GPU!
python transcribe_all.py

echo Done!
pause
