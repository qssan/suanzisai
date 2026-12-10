@echo off
setlocal
where.exe py.exe >nul 2>nul
if not errorlevel 1 (
    py -3 -c "import sys;sys.exit(sys.version_info < (3,8))" >nul 2>nul
    if not errorlevel 1 goto use_py
)
where.exe python.exe >nul 2>nul
if not errorlevel 1 (
    python -c "import sys;sys.exit(sys.version_info < (3,8))" >nul 2>nul
    if not errorlevel 1 goto use_python
)
echo Python 3.8+ is required on this Windows computer. Install Python from python.org/downloads/windows/ then reopen PowerShell.
exit /b 2
:use_py
py -3 "%~dp0ascend.py" %*
exit /b %errorlevel%
:use_python
python "%~dp0ascend.py" %*
exit /b %errorlevel%
