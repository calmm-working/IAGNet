@echo off
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\streamlit.exe" (
    "%~dp0.venv\Scripts\streamlit.exe" run "%~dp0demo_ui.py"
) else (
    python -m streamlit run "%~dp0demo_ui.py"
)
if errorlevel 1 pause
