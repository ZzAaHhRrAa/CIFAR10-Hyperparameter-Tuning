import torch
import torch.nn as nn
import torch.nn.functional as F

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