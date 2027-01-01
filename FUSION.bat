@echo off
rem Flake Hunter - checks what affirmative fusion added. Double-click me.
rem Uses the predictions TRAIN.bat saved: no training, no GPU work.
cd /d "%~dp0"
title Flake Hunter - fusion check
if not exist flake_dl.py (
  echo Put FUSION.bat and fusion_check.py in the FlakeHunter folder, next to flake_dl.py, then try again.
  pause
  exit /b 1
)
py fusion_check.py
if errorlevel 1 (
  echo.
  echo Something went wrong. Copy everything in this window and send it.
  pause
  exit /b 1
)
start "" notepad "runs\Graphene_fusion.md"
pause
