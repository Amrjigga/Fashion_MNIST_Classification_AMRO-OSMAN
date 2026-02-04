# Fashion-MNIST Classification Project

## Overview

This project compares two machine learning approaches for classifying 10 fashion product categories from the Fashion-MNIST dataset (70,000 grayscale images, 28×28 pixels):

1. **Convolutional Neural Network (CNN)** - TensorFlow/Keras
2. **Random Forest Classifier** - scikit-learn

### Quick Results

| Model | Accuracy | Training Time |
|-------|----------|-----------------|
| **CNN** | 90.99% | 75.5 seconds |
| **Random Forest** | 87.50% | 15.1 seconds |

**Recommendation**: CNN for production (better accuracy & generalization)

## Quick Start

### 1. Prerequisites
- Python 3.7+ 
- pip

### 2. Setup

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run the Project

```bash
python main.py
```

**Runtime**: ~5-10 minutes  
**Output**: Visualizations, metrics, and trained model in `results/` and `models/`

## Project Structure

```
fashion-mnist-classification/
├── main.py                 # Run this to train both models
├── requirements.txt        # Dependencies
├── config.py              # Hyperparameters
├── report/
│   └── REPORT.md          # Detailed 7+ page analysis
├── models/
│   └── cnn_model.h5       # Trained CNN model
└── results/
    ├── Visualizations (PNG files)
    ├── Metrics (CSV/JSON)
    └── Trained models
```

## What You Get

- **10+ visualizations**: Training curves, confusion matrices, comparisons
- **Detailed metrics**: Accuracy, precision, recall, F1-scores
- **Trained CNN model**: Ready for inference
- **Comprehensive report**: Full analysis in `report/REPORT.md`

## Dependencies

- TensorFlow (CNN)
- scikit-learn (Random Forest)
- NumPy, Pandas, Matplotlib, Seaborn

All installed via `requirements.txt`

## For More Details

See [report/REPORT.md](report/REPORT.md) for comprehensive analysis, methodology, and conclusions.
