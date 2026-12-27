@echo off
rem Double-click to choose different folders or get the newest version.
title Family Album - change folders or update
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher.ps1" -Change
if errorlevel 1 pause
