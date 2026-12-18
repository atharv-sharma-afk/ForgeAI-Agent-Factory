@echo off
REM One-time setup: creates .venv and installs dependencies
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup done. Next: install Ollama, then run:  ollama pull qwen2.5:3b
