@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:8766
python -B -X utf8 demo_alphaevolve.py --port 8766
if errorlevel 1 pause
