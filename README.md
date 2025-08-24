# Fraud Detection with PyOD AutoEncoder

Files:

- `src/train_autoencoder.py`  - training script. If `./data/creditcard.csv` exists it will be used; otherwise synthetic data is generated.
- `requirements.txt` - Python dependencies
- `artifacts/` - generated figures (error histogram)

Quick start (Windows / PowerShell):

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

1. Install requirements:

```powershell
pip install -r requirements.txt
```

1. Run the training script:

```powershell
python src/train_autoencoder.py
```

Notes:

- If you use the Kaggle credit card dataset, place `creditcard.csv` in the `data/` folder.
- TensorFlow is required to use the AutoEncoder in PyOD. If TensorFlow installation fails or GPU is needed, consider using CPU-only TensorFlow or the provided fallback (IsolationForest) for a quick smoke test.
