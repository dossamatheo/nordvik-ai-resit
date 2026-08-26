import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# Configuration
data_dir = 'carabiner_dataset'
batch_size = 16
num_epochs = 3 # Gardons ça court pour l'examen

# Transformations des images
data_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Chargement du dataset généré (on utilise le même dossier pour train/val pour la simplicité de la démo)
dataset = datasets.ImageFolder(data_dir, data_transforms)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
class_names = dataset.classes

# 1. Sélection d'un modèle pré-entraîné open-source (ResNet18)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(class_names)) # Adaptation aux 2 classes

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def evaluate_model(model, dataloader):
    model.eval()
    corrects = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == labels.data)
            total += labels.size(0)
    return corrects.double() / total

# --- ÉVALUATION AVANT FINE-TUNING ---
acc_before = evaluate_model(model, dataloader)
print(f"Précision AVANT fine-tuning (modèle brut) : {acc_before:.4f}")

# --- FINE-TUNING ---
print("Début de l'entraînement...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in dataloader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
    
    epoch_loss = running_loss / len(dataset)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f}")

# --- ÉVALUATION APRÈS FINE-TUNING ---
acc_after = evaluate_model(model, dataloader)
print(f"Précision APRÈS fine-tuning : {acc_after:.4f}")

# Sauvegarde du modèle pour l'API
torch.save(model.state_dict(), 'defect_model.pth')
print("Modèle sauvegardé sous 'defect_model.pth'.")