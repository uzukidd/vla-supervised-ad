@echo off
setlocal
rem Export in the existing WSL vla-supervised environment.
for %%I in ("%~dp0..") do set "PROJECT_DIR=%%~fI"
wsl.exe --cd "%PROJECT_DIR%" bash scripts/run_bev_dataset.sh %*
exit /b %ERRORLEVEL%
