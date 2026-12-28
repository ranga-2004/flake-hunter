@echo off
rem Flake Hunter - starts the app. Double-click me.
cd /d "%~dp0"
title Flake Hunter
if not exist mosaic_builder.py (
  echo Put RUN.bat in the FlakeHunter folder, next to mosaic_builder.py, then double-click it again.
  pause
  exit /b 1
)
echo Checking packages, installing any that are missing...
py -m pip install -q PyQt6 opencv-python numpy onnxruntime || goto fail
rem optional: dxcam = screen capture, pyserial = motorised stage, the rest = 2DMatGMM detector
py -m pip install -q dxcam pyserial numba scikit-image scikit-learn
if exist "runs\Graphene_resnet18.onnx" goto launch
if exist "runs\Graphene_resnet18.pt" (
  echo Preparing your trained models for the app...
  py flake_dl.py export
)
:launch
echo Starting Flake Hunter. Keep this window open while you use it.
py mosaic_builder.py
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo Something went wrong. Copy everything in this window and send it.
pause
exit /b 1
