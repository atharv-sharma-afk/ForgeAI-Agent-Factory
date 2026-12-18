@echo off
REM Runs both demos through the real pipeline (needs Ollama running + model pulled). Takes a while on CPU.
call .venv\Scripts\activate
python cli.py check || exit /b 1
python cli.py demo hr --unattended
python cli.py demo procurement --unattended
python cli.py demo unseen_it --unattended
