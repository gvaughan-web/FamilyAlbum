@echo off
rem Double-click this file to use Family Album. Nothing to type.
title Family Album
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher.ps1"
if errorlevel 1 pause
