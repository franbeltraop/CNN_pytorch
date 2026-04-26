#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as snb
from PIL import Image
import os
import time

from sklearn.metrics import confusion_matrix

import torch
import torchvision
from torchvision import datasets, transforms, models
from torchvision.transforms import v2
import torch.nn as nn
import torch.optim as optim
# %%
train_dir = r"seg_train\seg_train"
transform_original = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor()
])
transform_basic = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
])

train_dataset_original = datasets.ImageFolder(train_dir, transform=transform_original)
train_dataset_transformed = datasets.ImageFolder(train_dir, transform=transform_basic)
# %%
from torch.utils.data import DataLoader

batch_size = 4

train_loader_original = DataLoader(train_dataset_original,
                                   batch_size=batch_size,
                                   shuffle=True)

train_loader_transformed = DataLoader(train_dataset_transformed,
                                      batch_size=batch_size,
                                      shuffle=True)

# %%
images_original, labels_original = next(iter(train_loader_original))
images_transformed, labels_transformed = next(iter(train_loader_transformed))
# %%
def imshow(img, title=None):
    if torch.is_tensor(img):
        img = img.numpy()
    # img: (C, H, W) → (H, W, C)
    if img.ndim == 3 and img.shape[0] in [1, 3]:
        img = np.transpose(img, (1, 2, 0))
    plt.imshow(img)
    if title is not None:
        plt.title(title)
    plt.axis("off")
# %%
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
grid_orig = torchvision.utils.make_grid(images_original)
imshow(grid_orig)
plt.title("Imágenes originales (resize)")

plt.subplot(1, 2, 2)
grid_trans = torchvision.utils.make_grid(images_transformed)
imshow(grid_trans)
plt.title("Imágenes transformadas (ToTensor)")

plt.show()
# %%
transform_augmented = transforms.Compose([
    transforms.Resize((160, 160)),                 
    transforms.RandomResizedCrop(150, scale=(0.8, 1.0)),  
    transforms.RandomHorizontalFlip(p=0.5),       
    transforms.RandomRotation(degrees=20),       
    transforms.ColorJitter(brightness=0.3),       
    transforms.RandomGrayscale(p=0.1), 
    transforms.ToTensor(),
])
# %%
train_dataset_aug = datasets.ImageFolder(train_dir, transform=transform_augmented)

train_loader_aug = DataLoader(train_dataset_aug,
                              batch_size=batch_size,
                              shuffle=True)
# %%
images_aug, labels_aug = next(iter(train_loader_aug))

plt.figure(figsize=(5, 5))
grid_aug = torchvision.utils.make_grid(images_aug)
imshow(grid_aug)
plt.title("Imágenes con aumento")
plt.show()
# %%
import torch.nn.functional as F
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Conv1: entrada 3 canales, salida 32 filtros
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # -> (32, 150, 150)
        self.pool = nn.MaxPool2d(2, 2)                           # -> (32, 75, 75)
        # Conv2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # -> (64, 75, 75)
        # pool -> (64, 37, 37)

        # Cálculo: 150 → pool → 75 → pool → 37 (porque 75/2 = 37.5 → floor 37)
        self.fc1 = nn.Linear(64 * 37 * 37, 256)
        self.fc2 = nn.Linear(256, 6)  # 6 clases

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # (32, 75, 75)
        x = self.pool(F.relu(self.conv2(x)))  # (64, 37, 37)
        x = x.view(x.size(0), -1)             # flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = SimpleCNN()
# %%
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("Usando dispositivo:", device)
# %%
num_epochs = 30

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader_aug:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(train_dataset_aug)
    print(f"Época {epoch+1}/{num_epochs} - Pérdida: {epoch_loss:.4f}")
# %%
test_dir = r"seg_test\seg_test"

transform_test = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
])

test_dataset = datasets.ImageFolder(test_dir, transform=transform_test)

test_loader = DataLoader(test_dataset,
                         batch_size=32,
                         shuffle=False)
#%%
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Precisión final en test: {accuracy:.2f}%")
