@echo off
setlocal
set "MCM=F:\Anaconda\envs\mcm"
if not exist "%MCM%\pythonw.exe" (
    echo Python was not found in %MCM%.
    pause
    exit /b 1
)
set "PATH=%MCM%;%MCM%\Library\bin;%PATH%"
cd /d "%~dp0"
start "" "%MCM%\pythonw.exe" -B -m xiangqi %*
