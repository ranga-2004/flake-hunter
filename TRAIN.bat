@echo off
rem Flake Hunter - trains and scores the deep-learning detector. Double-click me.
cd /d "%~dp0"
title Flake Hunter - deep-learning training
if not exist flake_dl.py (
  echo Put TRAIN.bat in the FlakeHunter folder, next to flake_dl.py, then double-click it again.
  pause
  exit /b 1
)
echo.
echo === 1/7  PyTorch and GPU ===
py -c "import torch,sys; g=torch.cuda.is_available(); print('PyTorch', torch.__version__, '- GPU:', torch.cuda.get_device_name(0) if g else 'NOT FOUND'); sys.exit(0 if g else 1)"
if errorlevel 1 goto nogpu
echo Checking helper packages, installing any that are missing...
py -m pip install -q scikit-image scikit-learn joblib numba segmentation-models-pytorch pycocotools onnx onnxruntime || goto fail
echo.
echo === 2/7  Dataset ===
py flake_dl.py download || goto fail
echo.
echo === 3/7  Quick check ===
if exist "runs\Graphene_resnet34.done" (echo Models already trained - skipping the quick check.) else (py flake_dl.py train --encoder resnet34 --smoke || goto fail)
echo.
echo === 4/7  Training ResNet18 ===
py flake_dl.py train --encoder resnet18 || goto fail
echo.
echo === 5/7  Training ResNet34 ===
py flake_dl.py train --encoder resnet34 || goto fail
echo.
echo === 6/7  Training ResNet50 ===
py flake_dl.py train --encoder resnet50 || goto fail
echo.
echo === 7/7  Scoring on the test images ===
set "GMM="
if exist "..\2DMatGMM-main\GMMDetector" set "GMM=..\2DMatGMM-main"
if exist "%LOCALAPPDATA%\Programs\2DMatGMM-main\GMMDetector" set "GMM=%LOCALAPPDATA%\Programs\2DMatGMM-main"
if defined GMM (py flake_dl.py evaluate --gmm_repo "%GMM%" || goto fail) else (py flake_dl.py evaluate || goto fail)
py flake_dl.py export
echo.
echo DONE. Send this file: runs\Graphene_results.md
start "" notepad "runs\Graphene_results.md"
pause
exit /b 0

:nogpu
echo.
echo PyTorch cannot see the GPU. Run these two lines in any terminal, then start this file again:
echo    py -m pip uninstall -y torch torchvision
echo    py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
:fail
echo.
echo Stopped. Copy everything in this window and send it.
pause
exit /b 1
