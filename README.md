# CIFAR-10 Image Classification with MLOps Pipeline

```
A professional, production-ready computer vision pipeline designed to classify the CIFAR-10 dataset using a dynamic Convolutional Neural Network (CNN) in PyTorch. The project integrates corporate-level MLOps practices, employing **Optuna** for automated hyperparameter optimization and **MLflow** for experiment tracking and metric logging.
```

---

## 🛠️ Tech Stack & Key Features
- **Deep Learning Framework:** PyTorch (incorporating Dynamic Fully Connected layer mapping).
- **Hyperparameter Tuning:** Optuna (automated search for optimal filters and learning rates).
- **MLOps Experiment Tracking:** MLflow (structured logging of training losses, parameters, and evaluation metrics per trial).
- **Configuration Management:** YAML-based infrastructure settings.

---

## 📂 Project Structure
```text
CIFAR10/
├── data/                # Downloaded CIFAR-10 raw image bytes
├── notebooks/           # Exploratory Data Analysis & initial prototyping
├── src/                 # Main structural code directory
│   ├── models.py        # Object-Oriented PyTorch CNN architecture
│   └── train.py         # Optimization and training orchestration logic
├── config.yaml          # Centralized training configuration parameters
├── requirements.txt     # Frozen dependency versions
└── README.md            # Repository documentation