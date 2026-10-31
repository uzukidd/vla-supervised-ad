@echo off
rem Display-only +Y-forward correction / 仅修正显示。
setlocal
for /f "delims=" %%I in ('wsl.exe wslpath -a "%~dp0set_bev_viewer_y_forward.sh"') do set "RUN_SH=%%I"
if not defined RUN_SH exit /b 1
wsl.exe bash "%RUN_SH%" %*
exit /b %errorlevel%
