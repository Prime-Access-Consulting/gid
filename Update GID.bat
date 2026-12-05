@echo off
setlocal EnableExtensions DisableDelayedExpansion
title GID - Update
echo GID - Update
echo.
if not exist "%~dp0gid.py" goto :extract
if exist "%~dp0.git" (
    echo This copy of GID is a git checkout. Update it with git pull instead.
    goto :failed
)
set "GidUrl=https://github.com/Prime-Access-Consulting/gid/archive/refs/heads/main.zip"
set "GidZip=%TEMP%\gid-update-%RANDOM%.zip"
set "Tools=%SystemRoot%\System32"
echo This downloads the latest GID from GitHub and replaces GID's files in this folder.
echo Your ChatGPT sign-in and settings are kept.
echo.
echo Close any open GID window, then press any key to update.
pause >nul
echo Downloading...
"%Tools%\curl.exe" --fail --silent --show-error --location --output "%GidZip%" "%GidUrl%"
if errorlevel 1 goto :downloadfailed
"%Tools%\tar.exe" -tf "%GidZip%" | "%Tools%\findstr.exe" /c:"/gid.py" >nul
if errorlevel 1 goto :badzip
rem Unpacking replaces this file, so everything from here on runs as one block that is already read.
(
    "%Tools%\tar.exe" -xf "%GidZip%" -C "%~dp0." --strip-components=1
    if errorlevel 1 (
        del "%GidZip%" >nul 2>&1
        echo GID could not be updated. Check the message above and try again.
        echo.
        echo Press any key to close this window.
        pause >nul
        exit /b 1
    )
    del "%GidZip%" >nul 2>&1
    echo GID is up to date. Open Start GID to use it.
    echo.
    echo Press any key to close this window.
    pause >nul
    exit /b 0
)

:downloadfailed
del "%GidZip%" >nul 2>&1
echo The download failed. Check your internet connection and try again.
goto :failed
:badzip
del "%GidZip%" >nul 2>&1
echo The download was not a GID ZIP. Try again later.
goto :failed
:extract
echo In File Explorer, select Extract All on the GID ZIP, then open Update GID in the extracted folder.
:failed
echo.
echo Press any key to close this window.
pause >nul
exit /b 1
