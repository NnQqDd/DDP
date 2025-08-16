import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import random


random.seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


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


from tqdm import tqdm
def train(model, train_loader, criterion, optimizer, epoch):
    model.train()
    running_loss = 0.0
    device = next(model.parameters()).device
    for batch_idx, (data, target) in tqdm(enumerate(train_loader), total=len(train_loader)):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if (batch_idx + 1) % 100 == 0:
            running_loss = 0.0


def validate(model, val_loader, criterion):
    model.eval()
    test_loss = 0.0
    correct = 0
    device = next(model.parameters()).device
    with torch.no_grad():
        for data, target in tqdm(val_loader):
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            test_loss += criterion(outputs, target).item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == target).sum().item()

    test_loss /= len(val_loader)
    accuracy = 100. * correct / len(val_loader.dataset)
    print(f"Test Loss: {test_loss:.4f}, Accuracy: {accuracy:.2f}%")


gpu_ids = [0, 1, 2, 3] # 0 # [0] # [0, 1, 2, 3]
lr = 0.01
momentum = 0.9

model = DenseNet()
if isinstance(gpu_ids, list):
    model = model.to(f'cuda:{gpu_ids[0]}')
    print(f'Using GPUs {gpu_ids} with torch.nn.DataParallel')
    model = nn.DataParallel(
        model,
        device_ids=gpu_ids,
        output_device=0
    )
else:
    print(f'Using GPU {gpu_ids}.')
    model.to(f'cuda:{gpu_ids}')

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)


batch_size_per_gpu = 64
epochs = 5
if isinstance(gpu_ids, list): 
    batch_size = batch_size_per_gpu * len(gpu_ids)
else:
    batch_size = batch_size_per_gpu

train_images = np.load('train_images.npy') 
train_labels = np.load('train_labels.npy')
val_images   = np.load('val_images.npy')
val_labels   = np.load('val_labels.npy') 

# For speed measurement
train_images = np.concatenate([train_images, train_images, train_images], axis=0)
train_labels = np.concatenate([train_labels, train_labels, train_labels], axis=0)
val_images = np.concatenate([val_images, val_images, val_images], axis=0)
val_labels = np.concatenate([val_labels, val_labels, val_labels], axis=0)

train_images_tensor = torch.from_numpy(train_images).float()
train_labels_tensor = torch.from_numpy(train_labels).long()
val_images_tensor   = torch.from_numpy(val_images).float()
val_labels_tensor   = torch.from_numpy(val_labels).long()

train_dataset = TensorDataset(train_images_tensor, train_labels_tensor)
val_dataset   = TensorDataset(val_images_tensor, val_labels_tensor)
train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader    = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


for epoch in range(1, epochs + 1):
    train(model, train_loader, criterion, optimizer, epoch)
    validate(model, val_loader, criterion)


torch.save(model.module.state_dict(), 'mnist_DataParallel.pth')
print("Training complete. Model saved as mnist_DataParallel.pth")
