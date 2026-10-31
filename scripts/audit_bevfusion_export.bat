@echo off
rem Run the audit in WSL / 在 WSL 中执行只读核验。
rem Pass paths in WSL form, such as /mnt/d/... / 参数路径使用 /mnt/d/...。
setlocal
for /f "delims=" %%I in ('wsl.exe wslpath -a "%~dp0audit_bevfusion_export.sh"') do set "AUDIT_SH=%%I"
if not defined AUDIT_SH exit /b 1
wsl.exe bash "%AUDIT_SH%" %*
exit /b %errorlevel%
