@echo off
rem Double-click to start Family Album and open it in your browser.
title Family Album
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher.ps1"
if errorlevel 1 pause
