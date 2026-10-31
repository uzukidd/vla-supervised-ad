@echo off
rem Default checkpoint preview in WSL / 在 WSL 中运行默认权重。
rem Path arguments must use /mnt/d/... / 路径参数使用 WSL 格式。
setlocal
for /f "delims=" %%I in ('wsl.exe wslpath -a "%~dp0infer_bevfusion_default.sh"') do set "INFER_SH=%%I"
if not defined INFER_SH exit /b 1
wsl.exe bash "%INFER_SH%" %*
exit /b %errorlevel%
