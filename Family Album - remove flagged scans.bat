@echo off
rem Double-click to move the scans you flagged for deletion in the app out of the scans folder.
title Family Album - remove flagged scans
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher.ps1" -Purge
if errorlevel 1 pause
