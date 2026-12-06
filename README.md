# Deepfake Video Detection

A research prototype using:

- MobileNetV3-Small
- Bidirectional GRU
- Temporal Attention
- 8 uniformly sampled frames per video
- 160 x 160 RGB input
- ImageNet normalization

## 1. Install Python

Use Python 3.11 or 3.12 on Windows.

## 2. Open the project in VS Code

Extract the ZIP file.

In VS Code, choose File -> Open Folder and select:

Deepfake_Detection_VSCode

Open Terminal -> New Terminal.

## 3. Create a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Install PyTorch for CPU

```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## 5. Install remaining libraries

```powershell
pip install -r requirements.txt
```

## 6. Start the application

```powershell
streamlit run app.py
```

The application opens in your browser. Upload an MP4, AVI, MOV, or MKV video and click Analyse Video.

## Model files

- models/improved_model.pth: fine-tuned model
- models/original_best_model.pth: original checkpoint backup
- models/decision_threshold.json: validation-calibrated threshold

The improved model uses a REAL probability threshold of 0.53.

## Class mapping

- FAKE = 0
- REAL = 1

## Important limitations

The validation macro F1 was 0.8767 at the selected threshold. This is not an independent test score.

The previously evaluated official test baseline was 69% accuracy and 0.6897 macro F1 at the default 0.5 threshold. The official test set has not been used for this fine-tuning or threshold selection.

This is an experimental research model, not a forensic certification system. It may produce incorrect predictions, particularly on videos outside its training distribution.
