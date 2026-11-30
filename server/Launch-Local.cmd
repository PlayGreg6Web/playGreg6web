@echo off
setlocal
powershell -ExecutionPolicy Bypass -File "%~dp0..\tools\play_local.ps1" %*
exit /b %ERRORLEVEL%
