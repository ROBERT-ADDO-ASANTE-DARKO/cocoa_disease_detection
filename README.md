# Cocoa Disease Detection

Cocoa Disease Detection is a Streamlit application that uses a YOLO11 model to detect and classify cocoa pod conditions from uploaded images. The app can identify:

- Black pod
- Frosty pod
- Mirid damage
- Healthy pods

For detections, the app displays an annotated image, a detection breakdown with confidence scores, and recommended actions.

## Repository structure

```text
app.py                       Streamlit application
model/yolo11_cocoa_best.pt   YOLO11 model weights
requirements.txt             Python package requirements
```

## Requirements

- Python 3.10, 3.11, or 3.12
- `pip` and Python virtual-environment support
- Internet access for the initial package download
- The YOLO model file at `model/yolo11_cocoa_best.pt`

A CUDA-enabled PyTorch installation is optional. Ultralytics can use a CPU or GPU; CPU execution is sufficient for getting started.

## Installation (Windows)

Open PowerShell or Command Prompt in the repository directory. The following commands use a local virtual environment to avoid changing system packages.

### 1. Confirm Python is available

PowerShell:

```powershell
py --version
```

Command Prompt:

```bat
python --version
```

If Python is not installed or `py` is unavailable, install Python 3.10-3.12 from [python.org](https://www.python.org/downloads/) and enable **Add Python to PATH** during installation. Restart the terminal after installing Python.

### 2. Create and activate a virtual environment

PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, allow it for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Command Prompt:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

The virtual environment is active when `(.venv)` appears at the beginning of the terminal prompt.

### 3. Install packages

Upgrade the installer tooling, then install all application requirements:

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Ultralytics installs its PyTorch dependencies as needed. If package installation fails, try the same commands again after confirming that Python and `pip` are from the virtual environment:

```powershell
python -m pip --version
python -c "import sys; print(sys.executable)"
```

### 4. Verify the model file

From the repository root, confirm that the weights file exists:

```powershell
Test-Path .\model\yolo11_cocoa_best.pt
```

The command should print `True`. If it prints `False`, place the YOLO11 weights at `model/yolo11_cocoa_best.pt` or update the **Model Weights Path** value in the app sidebar.

## Launching the app

With the virtual environment active and the repository root as the current directory, run:

```powershell
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`. Open that URL in a browser. The same address can also be opened by clicking it in the terminal if supported.

To use another port:

```powershell
streamlit run app.py --server.port 8502
```

To stop the app, return to the terminal running Streamlit and press `Ctrl+C`.

## Using the app

1. Wait for **Model loaded successfully!** in the sidebar.
2. Adjust the confidence and IoU thresholds if needed.
3. Upload a JPG, JPEG, PNG, or WebP cocoa pod image.
4. Review the annotated result, detection table, and recommended actions.

The model weights path defaults to `model/yolo11_cocoa_best.pt`, relative to the repository root. If Streamlit is launched from another directory, use an absolute path or change to the repository root before launching.

## Installation (macOS/Linux)

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
streamlit run app.py
```

## Troubleshooting

- **`streamlit` or `python` is not recognized:** Confirm the virtual environment is active and try `python -m streamlit run app.py`.
- **Model loading error:** Verify the weights path and ensure `model/yolo11_cocoa_best.pt` exists.
- **Slow first inference:** The model and runtime may take time to initialize on the first run.
- **Package conflict or incomplete environment:** Remove `.venv`, create it again, and reinstall from `requirements.txt`.
- **OpenCV import error:** Reinstall the environment requirements with `python -m pip install --force-reinstall -r requirements.txt`.

## Package overview

- `streamlit`: web application interface
- `ultralytics`: YOLO model loading and inference
- `opencv-python`: image conversion and processing
- `numpy`: numerical array operations
- `pandas`: detection result tables
- `Pillow`: uploaded-image loading and conversion
