@echo off
setlocal EnableExtensions DisableDelayedExpansion
title GID - Generate Image Descriptions
echo GID - Generate Image Descriptions
echo.
if not exist "%~dp0gid.py" goto :extract
if not exist "%~dp0gid_gui.py" goto :extract
if not exist "%~dp0requirements.txt" goto :extract
if not exist "%~dp0prompts\default.md" goto :extract
if not "%~2"=="" (
    echo Drop one image or one folder of images onto Start GID at a time.
    goto :failed
)
set "PYTHONHOME="
set "PYTHONPATH="
set "GidEnv=%LOCALAPPDATA%\GID\venv"
set "GidRuntime=%GidEnv%\Scripts\python.exe"
if exist "%GidRuntime%" (
    "%GidRuntime%" -c "import sys; sys.exit(sys.version_info < (3, 8))" >nul 2>&1
    if not errorlevel 1 goto :packages
)
set "GidPython=py.exe"
set "GidVersion=-3"
"%GidPython%" %GidVersion% -c "import sys, venv; sys.exit(sys.version_info < (3, 8))" >nul 2>&1
if not errorlevel 1 goto :create
set "GidPython=python.exe"
set "GidVersion="
"%GidPython%" -c "import sys, venv; sys.exit(sys.version_info < (3, 8))" >nul 2>&1
if not errorlevel 1 goto :create
set "GidPython=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if exist "%GidPython%" goto :create
echo GID needs Python to run.
choice /c YN /m "Install Python 3.13 for your Windows account now"
if errorlevel 2 goto :finish
where winget.exe >nul 2>&1
if errorlevel 1 goto :getpython
winget.exe install --id Python.Python.3.13 --exact --source winget --scope user --accept-source-agreements --accept-package-agreements
if errorlevel 1 goto :getpython
if exist "%GidPython%" goto :create
echo Python was installed. Close this window and open Start GID again.
goto :finish

:create
echo Preparing GID for this Windows account. This can take a few minutes.
"%GidPython%" %GidVersion% -m venv "%GidEnv%"
if errorlevel 1 goto :setupfailed

:packages
echo Checking GID's setup. The first time, and after an update, this can take a few minutes.
rem wxPython, for GID's window, is taken only as a prebuilt package, never built from source.
"%GidRuntime%" -m pip --disable-pip-version-check --no-input install --quiet --only-binary=wxPython -r "%~dp0requirements.txt"
if errorlevel 1 goto :setupfailed
if not exist "%GidEnv%\Scripts\pythonw.exe" goto :setupfailed
if "%~1"=="" (
    start "" "%GidEnv%\Scripts\pythonw.exe" "%~dp0gid_gui.py"
) else (
    start "" "%GidEnv%\Scripts\pythonw.exe" "%~dp0gid_gui.py" "%~f1"
)
exit /b 0

:finish
echo.
echo Press any key to close this window.
pause >nul
exit /b 0

:extract
echo In File Explorer, select Extract All on the GID ZIP, then open Start GID in the extracted folder.
goto :failed
:getpython
echo Install Python for Windows from https://www.python.org/downloads/windows/ and open Start GID again.
goto :failed
:setupfailed
echo Setup could not finish. Check the message above and your internet connection, then open Start GID again.
:failed
echo.
echo Press any key to close this window.
pause >nul
exit /b 1
