@echo off
rem Build val viewer in WSL / 在WSL生成验证集查看器，路径使用 /mnt/d/...。
setlocal
for /f "delims=" %%I in ('wsl.exe wslpath -a "%~dp0build_bevfusion_val_viewer.sh"') do set "RUN_SH=%%I"
if not defined RUN_SH exit /b 1
wsl.exe bash "%RUN_SH%" %*
exit /b %errorlevel%
