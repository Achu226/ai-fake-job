@echo off
setlocal EnableExtensions
title Fake Job Fraud Detection Platform

rem ------------------------------------------------------------------
rem  One-click launcher for the Hybrid ML-DL Fake Job Detection Platform
rem  1. creates the virtual environment and installs packages (first run)
rem  2. initialises the database
rem  3. trains the baseline models if none exist and the dataset is present
rem  4. starts the Streamlit app at http://localhost:8501
rem ------------------------------------------------------------------

cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "PORT=8501"
set "PYTHONIOENCODING=utf-8"

echo.
echo  ==========================================================
echo   Hybrid ML-DL Fake Job and Recruitment Fraud Detection
echo  ==========================================================
echo.

rem ---- 1. Virtual environment --------------------------------------
if exist "%PY%" goto venv_ok
echo [1/4] Creating virtual environment...
where python >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python was not found on PATH. Install Python 3.10+ from python.org and try again.
    goto fail
)
python -m venv .venv --system-site-packages
if errorlevel 1 goto fail
echo [1/4] Installing required packages - this can take several minutes...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Package installation failed. See the messages above.
    goto fail
)
goto venv_done
:venv_ok
echo [1/4] Virtual environment found.
:venv_done

"%PY%" -c "import streamlit, sklearn, sqlalchemy" >nul 2>nul
if errorlevel 1 (
    echo       Some packages are missing - installing requirements...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
)

rem ---- 2. Database ---------------------------------------------------
echo [2/4] Initialising database...
"%PY%" scripts\initialize_database.py >nul
if errorlevel 1 (
    echo ERROR: Database initialisation failed.
    goto fail
)

rem ---- 3. Models ------------------------------------------------------
if exist "artifacts\registry.json" (
    echo [3/4] Trained models found.
    goto models_done
)
if not exist "data\raw\fake_job_postings.csv" (
    echo [3/4] No trained models and no dataset found.
    echo       Put fake_job_postings.csv in data\raw\ and train from the Model Training page,
    echo       or run: .venv\Scripts\python scripts\train_baseline.py
    goto models_done
)
echo [3/4] No trained models yet.
choice /C YN /T 20 /D N /M "      Train the baseline ML models now (about 6-9 minutes)"
if errorlevel 2 (
    echo       Skipped. You can train later from the Model Training page.
    goto models_done
)
"%PY%" scripts\train_baseline.py
if errorlevel 1 echo WARNING: Training failed - the app will start without models.
:models_done
if not exist "artifacts\social\profile_models.joblib" if exist "data\raw\social\instagram_fake_profiles.csv" (
    echo       Training the recruiter-profile models - about 30 seconds...
    "%PY%" scripts\train_social.py
)

rem ---- 4. Launch -------------------------------------------------------
echo [4/4] Starting the app at http://localhost:%PORT%
echo       Keep this window open. Press Ctrl+C here to stop the app.
echo.
"%PY%" -m streamlit run app.py --server.port %PORT% --server.headless false
if errorlevel 1 goto fail
goto end

:fail
echo.
echo The platform could not be started. Read the messages above for the reason.
pause
exit /b 1

:end
endlocal
