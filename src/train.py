import os
import yaml
import torch
import torchvision
import torch.nn as nn
from torchvision import transforms
import optuna
import mlflow

# Import the model architecture from our models.py file
from models import DynamicCNN

# ==========================================
# 1. DYNAMIC PATHS & CONFIG LOAD
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
config_path = os.path.join(project_root, 'config.yaml')
data_path = os.path.join(project_root, 'data')

with open(config_path) as f:
    config = yaml.safe_load(f)

batch_size = config['data']['batch_size']
num_workers = config['data']['num_workers']
epochs = config['training']['epochs']

# ==========================================
# 2. DATA PREPARATION
# ==========================================
data_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = torchvision.datasets.CIFAR10(root=data_path, train=True, download=True, transform=data_transforms)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

test_dataset = torchvision.datasets.CIFAR10(root=data_path, train=False, download=True, transform=data_transforms)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# ==========================================
# 3. OPTUNA & MLFLOW OBJECTIVE FUNCTION
# ==========================================
def objective(trial):
    # Suggesting hyperparameters
    conv1_filters = trial.suggest_int('conv1_filters', 16, 64)
    conv2_filters = trial.suggest_int('conv2_filters', 32, 128)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    
    # MLflow Nested Run for tracking this specific trial
    with mlflow.start_run(run_name=f"Trial_{trial.number}", nested=True):
        # Log hyperparameters to MLflow
        mlflow.log_params({
            "conv1_filters": conv1_filters,
            "conv2_filters": conv2_filters,
            "learning_rate": lr
        })
        
        # Initialize components
        model = DynamicCNN(conv1_filters, conv2_filters)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
        # --- Training Loop ---
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            for batch_images, batch_labels in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_images)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            
            # Log epoch loss to MLflow
            epoch_loss = running_loss / len(train_loader)
            mlflow.log_metric(f"loss_epoch_{epoch}", epoch_loss, step=epoch)
                
        # --- Validation Loop ---
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_images, batch_labels in test_loader:
                outputs = model(batch_images)
                _, preds = torch.max(outputs, dim=1)
                correct += (preds == batch_labels).sum().item()
                total += batch_labels.size(0)
                
        val_accuracy = correct / total
        
        # Log final evaluation metric to MLflow
        mlflow.log_metric("final_val_accuracy", val_accuracy)
        
        return val_accuracy

# ==========================================
# 4. RUN EXPERIMENT
# ==========================================
if __name__ == "__main__":
    # Set the MLflow experiment name
    mlflow.set_experiment("CIFAR10_Hyperparameter_Tuning")
    
    print("\n--- Starting Professional Tuning with Optuna & MLflow ---")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=3)
    
    print("\n--- Optimization Process Finished! ---")
    print("Best Hyperparameters:", study.best_params)
    print(f"Best Validation Accuracy: {study.best_value * 100:.2f}%")