@echo off
rem Cache in WSL / 在 WSL 中缓存；路径参数使用 /mnt/d/...。
setlocal
for /f "delims=" %%I in ('wsl.exe wslpath -a "%~dp0cache_bevfusion_surface_features.sh"') do set "RUN_SH=%%I"
if not defined RUN_SH exit /b 1
wsl.exe bash "%RUN_SH%" %*
exit /b %errorlevel%
