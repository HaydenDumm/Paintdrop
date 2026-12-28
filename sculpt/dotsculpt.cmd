@echo off
rem Runs dotsculpt.py with the Python that comes with Blender, so nothing else has to be installed.
setlocal
set "PY="
for /f "delims=" %%P in ('dir /b /s /o:n "C:\Program Files\Blender Foundation\python.exe" 2^>nul') do set "PY=%%P"
if not defined PY set "PY=python"
"%PY%" "%~dp0dotsculpt.py" %*
