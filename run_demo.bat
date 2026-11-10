@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\streamlit.exe" run "%~dp0demo_ui.py"
