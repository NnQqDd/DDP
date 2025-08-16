import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.parallel import data_parallel
from tqdm import tqdm
import numpy as np
import random

# Reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class DenseNet(nn.Module):
    def __init__(self, input_size=784, hidden_sizes=[512, 256, 128], num_classes=10):
        super().__init__()
        layers = []
        in_features = input_size
        for h in hidden_sizes:
            layers += [nn.Linear(in_features, h), nn.ReLU(inplace=True)]
            in_features = h
        layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


def train(model, train_loader, criterion, optimizer, device_ids, output_device):
    model.train()
    running_loss = 0.0
    for batch_idx, (data, target) in enumerate(tqdm(train_loader)):
        optimizer.zero_grad()
        outputs = data_parallel(model, data, device_ids=device_ids, output_device=output_device)
        loss = criterion(outputs.to(outputs.device), target.to(outputs.device))
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if (batch_idx + 1) % 100 == 0:
            running_loss = 0.0


def validate(model, val_loader, criterion, device_ids, output_device):
    model.eval()
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for data, target in tqdm(val_loader):
            outputs = data_parallel(model, data, device_ids=device_ids, output_device=output_device)
            loss = criterion(outputs.to(outputs.device), target.to(outputs.device))
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == target.to(outputs.device)).sum().item()

    avg_loss = total_loss / len(val_loader)
    accuracy = 100. * correct / len(val_loader.dataset)
    print(f"Validation Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")



gpu_ids = [0, 1, 2, 3]  # [0] # [0, 1, 2, 3]
output_device = gpu_ids[0]

lr = 0.01
momentum = 0.9
batch_size_per_gpu = 64
batch_size = batch_size_per_gpu * max(1, len(gpu_ids))
epochs = 5

model = DenseNet().to(f'cuda:{output_device}')

criterion = nn.CrossEntropyLoss().to(f'cuda:{output_device}')
optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)

train_images = np.load('train_images.npy')
train_labels = np.load('train_labels.npy')
val_images   = np.load('val_images.npy')
val_labels   = np.load('val_labels.npy')

# For speed measurement
train_images = np.concatenate([train_images, train_images, train_images], axis=0)
train_labels = np.concatenate([train_labels, train_labels, train_labels], axis=0)
val_images = np.concatenate([val_images, val_images, val_images], axis=0)
val_labels = np.concatenate([val_labels, val_labels, val_labels], axis=0)

train_dataset = TensorDataset(torch.from_numpy(train_images).float(),
                         torch.from_numpy(train_labels).long())
val_dataset   = TensorDataset(torch.from_numpy(val_images).float(),
                         torch.from_numpy(val_labels).long())

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

for epoch in range(1, epochs + 1):
    print(f"\nEpoch {epoch}/{epochs}")
    train(model, train_loader, criterion, optimizer, gpu_ids, output_device)
    validate(model, val_loader, criterion, gpu_ids, output_device)

torch.save(model.state_dict(), 'mnist_data_parallel.pth')
print("Training complete. Model saved as mnist_data_parallel.pth")