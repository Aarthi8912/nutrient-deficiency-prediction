# 🏥 AGAE-MTL Project — Execution Guide
## Micronutrient Deficiency Prediction System

---

## 📁 Project Folder Structure

```
nutrient_deficiency_project1/
│
├── data/
│   └── nfhs5_enhanced.csv          ← Dataset (NFHS-5)
│
├── models/
│   ├── multitask_model.py           ← AGAE-MTL architecture
│   ├── attention.py                 ← Feature Attention module
│   └── autoencoder.py              ← Denoising Autoencoder
│
├── app_enhanced.py                  ← Main Streamlit App
├── train_enhanced.py                ← Model Training Script
├── prepare_enhanced_dataset.py      ← Dataset Preparation
├── compare_extensive.py             ← Model Comparison Charts
├── generate_feature_importance.py   ← Feature Importance Plot
├── generate_flowchart.py            ← System Flowchart Generator
├── requirements.txt                 ← Python Dependencies
│
├── nutrition_mtl_model_enhanced.pth ← Saved Model (after training)
├── scaler_enhanced.pkl              ← Saved Scaler (after training)
├── encoders_enhanced.pkl            ← Saved Encoders (after training)
└── clinical_threshold.txt           ← Saved Threshold (after training)
```

---

## ⚙️ STEP 1 — Install Python

- Make sure **Python 3.9 or 3.10** is installed.
- Check version:
  ```
  python --version
  ```

---

## ⚙️ STEP 2 — Open Terminal in Project Folder

1. Open **Windows PowerShell** or **Command Prompt**
2. Navigate to your project folder:
   ```
   cd C:\Users\Administrator\Documents\nutrient_deficiency_project1
   ```

---

## ⚙️ STEP 3 — Install All Dependencies

Run this once to install all required packages:

```bash
pip install -r requirements.txt
```

**What gets installed:**
| Package | Purpose |
|---|---|
| `streamlit` | Web UI Dashboard |
| `torch` | PyTorch Deep Learning |
| `numpy` | Numerical Operations |
| `pandas` | Data Handling |
| `matplotlib` | Charts & Plots |
| `scikit-learn` | ML Metrics (Accuracy, F1, etc.) |
| `reportlab` | PDF Report Generation |
| `seaborn` | Statistical Visualization |
| `Pillow` | Image Processing |

---

## ⚙️ STEP 4 — (Optional) Prepare Dataset

> ⚠️ Skip if `data/nfhs5_enhanced.csv` already exists.

If you need to regenerate the enhanced dataset from raw NFHS5 data:

```bash
python prepare_enhanced_dataset.py
```

---

## ⚙️ STEP 5 — Train the Model

> ⚠️ Skip if these files already exist:
> - `nutrition_mtl_model_enhanced.pth`
> - `scaler_enhanced.pkl`
> - `encoders_enhanced.pkl`
> - `clinical_threshold.txt`

To train from scratch:

```bash
python train_enhanced.py
```

**What it does:**
- Loads `data/nfhs5_enhanced.csv`
- Trains the AGAE-MTL model for up to 200 epochs
- Uses early stopping (patience = 30)
- Saves the best model automatically
- Calibrates the clinical threshold for 100% Recall
- Saves: `.pth`, `.pkl`, and `clinical_threshold.txt`

**Expected output:**
```
Loading Data for High-Precision Optimization...
Calibrating Model for Realistic Predictions...
Epoch 1 | Loss: 0.4821 | Acc: 67.50% | Best: 67.50%
Epoch 2 | Loss: 0.4103 | Acc: 72.10% | Best: 72.10%
...
⏹ Early stopping at epoch 87
Clinical Calibration for 100% Recall...
🎯 Optimized Threshold: 0.160 | Final Accuracy: 65.2%
```

---

## ⚙️ STEP 6 — (Optional) Generate Comparison Charts

Generates the model performance comparison chart used in the Research tab:

```bash
python compare_extensive.py
```

Saves: `extensive_model_comparison.png`

---

## ⚙️ STEP 7 — (Optional) Generate Feature Importance Plot

```bash
python generate_feature_importance.py
```

Saves: `feature.png`

---

## ✅ STEP 8 — Run the Streamlit App

**This is the main step to launch the web application:**

```bash
streamlit run app_enhanced.py
```

**Then open your browser and go to:**
```
http://localhost:8501
```

---

## 🖥️ App Navigation

| Tab | Purpose |
|---|---|
| 🚀 **Patient Assessment** | Enter patient data & get AI risk prediction |
| 🔬 **Research Evidence** | View Confusion Matrix, Accuracy, F1, Recall, Precision |
| 📋 **Case Study Library** | See reference clinical cases |

---

## 📊 Risk Level Guide

| Risk Level | Condition |
|---|---|
| 🟢 **Low Risk** | AI Probability < 16% AND BMI ≥ 18.5 AND No severe anemia |
| 🟡 **Moderate Risk** | AI Probability ≥ 16% OR BMI < 18.5 OR Mild/Moderate Anemia |
| 🔴 **High Risk** | BMI < 17.0 OR Severe Anemia (Hb critically low) |

### Anemia Codes
| Level | Hemoglobin Status |
|---|---|
| Severe | Very low Hb — Immediate intervention |
| Moderate | Low Hb — Clinical monitoring |
| Mild | Slightly low Hb — Dietary support |
| Normal | Normal Hb — No anemia |

---

## 🚨 Common Errors & Fixes

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'streamlit'` | Run `pip install -r requirements.txt` |
| `FileNotFoundError: nutrition_mtl_model_enhanced.pth` | Run `python train_enhanced.py` first |
| `FileNotFoundError: data/nfhs5_enhanced.csv` | Run `python prepare_enhanced_dataset.py` first |
| `Port 8501 already in use` | Run `streamlit run app_enhanced.py --server.port 8502` |
| `torch not found` | Run `pip install torch` separately |

---

## 🔁 Full Execution Order (First Time Setup)

```
STEP 1: python --version            ← Check Python 3.9/3.10
STEP 2: cd <project_folder>         ← Go to project folder
STEP 3: pip install -r requirements.txt
STEP 4: python prepare_enhanced_dataset.py   ← (if CSV missing)
STEP 5: python train_enhanced.py             ← (if .pth missing)
STEP 6: python compare_extensive.py          ← (optional charts)
STEP 7: streamlit run app_enhanced.py        ← LAUNCH APP ✅
```

## 🔁 Quick Start (Model Already Trained)

```
cd C:\Users\Administrator\Documents\nutrient_deficiency_project1
streamlit run app_enhanced.py
```

---

*AGAE-MTL v2.1 — Attention-Guided Autoencoder Multi-Task Learning*
*Dataset: NFHS-5 India | Model: PyTorch | UI: Streamlit*
