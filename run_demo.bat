@echo off
rem VisionID live demo launcher for Windows. Double-click, or: run_demo.bat "Display Name"
rem Uses the project's own venv python directly, so the venv does not have to be activated.
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo venv python not found: venv\Scripts\python.exe
    echo Create it once:  python -m venv venv  then  venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)
if "%~1"=="" (
    "venv\Scripts\python.exe" scripts\webcam_demo.py
) else (
    "venv\Scripts\python.exe" scripts\webcam_demo.py --name "%~1"
)
if errorlevel 1 pause
