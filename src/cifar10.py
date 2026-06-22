import torch
import torchvision
import yaml
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import optuna

# ==========================================
# 1. LOAD CONFIGURATION
# ==========================================
with open('../config.yaml') as f:
    config = yaml.safe_load(f)

batch_size = config['data']['batch_size']
num_workers = config['data']['num_workers']
epochs = config['training']['epochs']  # e.g., 5 epochs from yaml

# ==========================================
# 2. DATA PREPARATION (TRAIN & TEST)
# ==========================================
data_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Training dataset and loader
train_dataset = torchvision.datasets.CIFAR10(
    root='../data', train=True, download=True, transform=data_transforms
)
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
)

# Validation/Test dataset and loader
test_dataset = torchvision.datasets.CIFAR10(
    root='../data', train=False, download=True, transform=data_transforms
)
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
)

# ==========================================
# 3. DYNAMIC & STANDARD CNN ARCHITECTURE
# ==========================================
class DynamicCNN(nn.Module):
    def __init__(self, conv1_filters, conv2_filters):
        super(DynamicCNN, self).__init__()
        
        # Block 1: Conv -> ReLU -> MaxPool (Reduces 32x32 to 16x16)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=conv1_filters, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 2: Conv -> ReLU -> MaxPool (Reduces 16x16 to 8x8)
        self.conv2 = nn.Conv2d(in_channels=conv1_filters, out_channels=conv2_filters, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Dynamic flattening calculation: 8 * 8 spatial dimensions left after pooling
        self.flatten_features = conv2_filters * 8 * 8
        
        # Fully Connected layers
        self.fc1 = nn.Linear(self.flatten_features, 128)
        self.fc2 = nn.Linear(128, 10)  # 10 output classes for CIFAR-10
        
    def forward(self, x):
        # Feature extraction
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        
        # Flattening
        x = x.view(x.size(0), -1)
        
        # Classification layers
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# ==========================================
# 4. OPTUNA OBJECTIVE FUNCTION (TRAIN & VAL)
# ==========================================
def objective(trial):
    # Suggesting hyperparameters
    conv1_filters = trial.suggest_int('conv1_filters', 16, 64)
    conv2_filters = trial.suggest_int('conv2_filters', 32, 128)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    
    # Initialize model, loss function, and optimizer
    model = DynamicCNN(conv1_filters, conv2_filters)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # --- Training Loop ---
    for epoch in range(epochs):
        model.train()  # Set model to training mode
        for batch_images, batch_labels in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_images)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            
    # --- Validation Loop (Testing the model's true capability) ---
    model.eval()  # Set model to evaluation mode
    correct = 0
    total = 0
    
    with torch.no_grad():  # Turn off gradients calculation for speed and memory saving
        for batch_images, batch_labels in test_loader:
            outputs = model(batch_images)
            _, preds = torch.max(outputs, dim=1)
            correct += (preds == batch_labels).sum().item()
            total += batch_labels.size(0)
            
    # Calculate final validation accuracy for this trial
    val_accuracy = correct / total
    return val_accuracy

# ==========================================
# 5. RUN HYPERPARAMETER TUNING
# ==========================================
print("\n--- Initializing Professional Optuna Study ---")
study = optuna.create_study(direction="maximize")

# Running the study for 3 dynamic trials
study.optimize(objective, n_trials=3)

print("\n--- Optimization Process Finished Successfully! ---")
print("Best Hyperparameters found:", study.best_params)
print(f"Best Validation Accuracy achieved: {study.best_value * 100:.2f}%")