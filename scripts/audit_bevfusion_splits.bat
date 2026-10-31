@echo off
rem Audit official scene splits via WSL / 通过 WSL 核验场景划分。
setlocal
for /f "delims=" %%I in ('wsl.exe wslpath -a "%~dp0audit_bevfusion_splits.sh"') do set "AUDIT_SH=%%I"
if not defined AUDIT_SH exit /b 1
wsl.exe bash "%AUDIT_SH%" %*
exit /b %errorlevel%
