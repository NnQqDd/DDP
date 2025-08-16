import os
import random
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler
from setproctitle import setproctitle

setproctitle('DDP Training Test')
# -----------------------
# === CONSTANTS (no args) ===
# -----------------------
EPOCHS = 5
BATCH_SIZE_PER_GPU = 64
LR = 0.01
MOMENTUM = 0.9
NUM_WORKERS = 4
SEED = 42

TRAIN_IMAGES_PATH = "train_images.npy"
TRAIN_LABELS_PATH = "train_labels.npy"
VAL_IMAGES_PATH = "val_images.npy"
VAL_LABELS_PATH = "val_labels.npy"

# -----------------------
# Model
# -----------------------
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


# -----------------------
# DDP helpers
# -----------------------
def setup_distributed(backend="nccl", init_method="env://"):
    dist.init_process_group(backend=backend, init_method=init_method)


def cleanup_distributed():
    dist.destroy_process_group()


# -----------------------
# Train / Validate
# -----------------------
def train(epoch, model, train_loader, criterion, optimizer, device, rank):
    model.train()
    running_loss = 0.0

    it = enumerate(train_loader)
    if rank == 0:
        it = tqdm(it, total=len(train_loader), desc=f"Epoch {epoch} [train]")

    for batch_idx, (data, target) in it:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if rank == 0 and (batch_idx + 1) % 100 == 0:
            it.set_postfix({'loss': running_loss / (batch_idx + 1)})


def validate(model, val_loader, criterion, device, rank):
    model.eval()
    local_loss_sum = 0.0
    local_correct = 0
    local_num_samples = 0

    with torch.no_grad():
        it = val_loader
        if rank == 0:
            it = tqdm(val_loader, desc="Validation")

        for data, target in it:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            outputs = model(data)
            loss = criterion(outputs, target)

            bs = target.size(0)
            local_loss_sum += loss.item() * bs
            _, preds = torch.max(outputs, 1)
            local_correct += (preds == target).sum().item()
            local_num_samples += bs

    # Aggregate across processes
    loss_tensor = torch.tensor([local_loss_sum], dtype=torch.float64, device=device)
    correct_tensor = torch.tensor([local_correct], dtype=torch.long, device=device)
    samples_tensor = torch.tensor([local_num_samples], dtype=torch.long, device=device)

    dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(correct_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(samples_tensor, op=dist.ReduceOp.SUM)

    total_loss = loss_tensor.item() / samples_tensor.item()
    total_correct = correct_tensor.item()
    total_samples = samples_tensor.item()
    accuracy = 100.0 * (total_correct / total_samples)

    if rank == 0:
        print(f"Validation -- Loss: {total_loss:.4f}, Accuracy: {accuracy:.2f}%")
    return total_loss, accuracy


def main():
    # torchrun will set LOCAL_RANK, RANK, WORLD_SIZE
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", local_rank))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # choose backend
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"

    # seeds per-rank
    seed = SEED + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # init
    setup_distributed(backend=backend)

    # device for this process
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(local_rank)

    if rank == 0:
        print(f"Starting DDP training: world_size={world_size}, backend={backend}, device={device}")

    # model
    model = DenseNet()
    model.to(device)

    ddp_model = nn.parallel.DistributedDataParallel(
        model,
        device_ids=[local_rank] if use_cuda else None,
    )

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(ddp_model.parameters(), lr=LR, momentum=MOMENTUM)

    # load data (each process loads full dataset; sampler partitions)
    train_images = np.load(TRAIN_IMAGES_PATH)
    train_labels = np.load(TRAIN_LABELS_PATH)
    val_images = np.load(VAL_IMAGES_PATH)
    val_labels = np.load(VAL_LABELS_PATH)

    # keep same behavior as your original (optional repetition for speed measurement)
    train_images = np.concatenate([train_images, train_images, train_images], axis=0)
    train_labels = np.concatenate([train_labels, train_labels, train_labels], axis=0)
    val_images = np.concatenate([val_images, val_images, val_images], axis=0)
    val_labels = np.concatenate([val_labels, val_labels, val_labels], axis=0)

    train_images_tensor = torch.from_numpy(train_images).float()
    train_labels_tensor = torch.from_numpy(train_labels).long()
    val_images_tensor = torch.from_numpy(val_images).float()
    val_labels_tensor = torch.from_numpy(val_labels).long()

    train_dataset = TensorDataset(train_images_tensor, train_labels_tensor)
    val_dataset = TensorDataset(val_images_tensor, val_labels_tensor)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE_PER_GPU,
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE_PER_GPU,
        sampler=val_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=use_cuda,
    )

    # training loop
    for epoch in range(1, EPOCHS + 1):
        train_sampler.set_epoch(epoch)  # important for shuffling
        train(epoch, ddp_model, train_loader, criterion, optimizer, device, rank)
        validate(ddp_model, val_loader, criterion, device, rank)

    # save only on rank 0
    if rank == 0:
        state_dict = ddp_model.module.state_dict() if hasattr(ddp_model, "module") else ddp_model.state_dict()
        torch.save(state_dict, "mnist_DDP.pth")
        print("Training complete. Model saved as mnist_DDP.pth")

    cleanup_distributed()


if __name__ == "__main__":
    main()