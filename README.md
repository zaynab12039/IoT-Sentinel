# IoT-Sentinel

An RFID-based security monitoring dashboard using machine learning to analyze physical access events and detect potentially suspicious behavior.

## Features
- RFID access monitoring
- 8 behavioral features
- Five ML models: SVM, KNN, Decision Tree, Random Forest and XGBoost
- Model evaluation and comparison
- Synthetic RFID datasets
- TrustConnect API integration

## Architecture
- `dashboard/`: Streamlit application
- `dataset/RFID/`: Synthetic datasets
- `training/rfid/`: Training and preprocessing
- `models/rfid_models/`: Trained models
- `results/rfid_metrics/`: Evaluation results

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd IoT-Sentinel