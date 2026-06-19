import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import os

# Konfiguracja i Hiperparametry
DATA_DIR = "dataset"
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Używane urządzenie: {DEVICE}")

# Transformacje danych
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Podział na Train/Val
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"

# Wczytujemy zbiór treningowy i testowy
train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=data_transforms)
val_dataset = datasets.ImageFolder(root=TEST_DIR, transform=data_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

class_names = train_dataset.classes
num_classes = len(class_names)
print(f"Znalezione klasy: {class_names} (Sztuk: {num_classes})")
print(f"Zdjęć treningowych: {len(train_dataset)}")
print(f"Zdjęć testowych: {len(val_dataset)}")

# Ładujemy ResNet18 z domyślnymi wagami z ImageNet
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Zamrażamy wszystkie warstwy bazowe
for param in model.parameters():
    param.requires_grad = False

# Podmieniamy ostatnią warstwę liniową na dopasowaną do 6 klas
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(DEVICE)

# Funkcja kosztu i Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

# Pętla treningowa
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_dataset)

    # Walidacja
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_acc = correct / total
    print(f"Epoka {epoch + 1}/{EPOCHS} -> Loss: {epoch_loss:.4f} | Val Acc: {val_acc:.4f}")

# Zapisanie modelu PyTorch na dysku
torch.save(model.state_dict(), "garbage_resnet18.pth")
print("Model PyTorch zapisany!")