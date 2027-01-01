@echo off
rem Flake Hunter - trains ResNet18 from two more random starts and reports how much the scores move.
rem Needs TRAIN.bat to have finished once. Each run takes about as long as the ResNet18 run did there.
cd /d "%~dp0"
title Flake Hunter - repeated training
if not exist "runs\Graphene_resnet18.done" (
  echo Run TRAIN.bat first: this repeats its ResNet18 training.
  pause
  exit /b 1
)
echo Keep the laptop plugged in and this window open. You can stop and start it again: finished runs are kept.
py flake_dl.py repeat --encoder resnet18 --runs 3
if errorlevel 1 (
  echo.
  echo Stopped. Copy everything in this window and send it.
  pause
  exit /b 1
)
start "" notepad "runs\Graphene_resnet18_repeat.md"
pause
