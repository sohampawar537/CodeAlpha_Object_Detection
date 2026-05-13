@echo off
echo Installing GPU support for PyTorch (NVIDIA CUDA)...
echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat

if errorlevel 1 (
    echo Error: Failed to activate venv
    pause
    exit /b 1
)

echo Uninstalling CPU PyTorch...
python -m pip uninstall -y torch torchvision torchaudio

echo Installing GPU PyTorch (CUDA 11.8)...
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo Reinstalling ultralytics with GPU support...
python -m pip install --upgrade --force-reinstall ultralytics

echo.
echo ✓ GPU PyTorch installation complete!
echo.
echo Verifying installation...
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device: {torch.cuda.get_device_name() if torch.cuda.is_available() else \"None\"}')"

echo.
echo Now try: python object_tracking.py --source 0
echo.
pause
