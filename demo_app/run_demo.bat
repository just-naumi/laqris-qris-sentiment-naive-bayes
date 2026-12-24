@echo off
title LaQris Feedback Demo - Multinomial Naive Bayes
echo Menjalankan server demo LaQris (Multinomial Naive Bayes)...
cd /d "%~dp0"
if exist "..\..\.venv-gpu\Scripts\python.exe" (
    "..\..\.venv-gpu\Scripts\python.exe" app.py
) else (
    python app.py
)
pause
