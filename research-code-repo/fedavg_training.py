# Federated training using FedAvg - 5 owners, 15 rounds
# Checkpoint is saved after every round, so training can be resumed.
import copy
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

# Settings
NUM_OWNERS = 5
ROUNDS = 15
LOCAL_EPOCHS = 1
BATCH_SIZE = 128
LR = 0.01
MOMENTUM = 0.9
SEED = 42

CHECKPOINT_FILE = "fedavg15_checkpoint.pth"
HISTORY_FILE = "fedavg15_history.txt"
BEST_FILE = "fedavg_global_best15.pth"
FINAL_FILE = "fedavg_global_round15.pth"

torch.manual_seed(SEED)
random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, flush=True)
if device.type == "cpu":
    print("Running on CPU - this will take time.", flush=True)


def atomic_save(obj, path):
    # save to a temp file first, then replace the old file
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        for i, acc in enumerate(history, 1):
            f.write(f"Round {i:2d}: {acc:.2f}%\n")
        f.write(json.dumps({"history": history}) + "\n")

# ---------------- Data: CIFAR-10 ----------------
train_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
test_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

train_data = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)
test_data = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

# split 50,000 images equally among 5 owners (10,000 each)
indices = list(range(len(train_data)))
random.Random(SEED).shuffle(indices)
owner_loaders = []
per_owner = len(train_data) // NUM_OWNERS
for i in range(NUM_OWNERS):
    part = indices[i * per_owner:(i + 1) * per_owner]
    owner_loaders.append(
        DataLoader(Subset(train_data, part), batch_size=BATCH_SIZE,
                   shuffle=True, num_workers=0)
    )

# ResNet-18 modified for CIFAR-10
def make_model():
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # no maxpool for small 32x32 images
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(device)

def evaluate(model):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total

def train_local(model, loader):
    model.train()
    opt = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(LOCAL_EPOCHS):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}

# FedAvg training rounds
global_model = make_model()
history = []
start_round = 1

if os.path.exists(CHECKPOINT_FILE):
    checkpoint = torch.load(CHECKPOINT_FILE, map_location=device)
    global_model.load_state_dict(checkpoint["model_state"])
    history = list(checkpoint["history"])
    start_round = int(checkpoint["completed_round"]) + 1
    if start_round <= ROUNDS:
        print(f"Checkpoint found: {checkpoint['completed_round']} rounds done. "
              f"Resuming from round {start_round}.", flush=True)
        print(f"Delete {CHECKPOINT_FILE} for a fresh start.", flush=True)
    else:
        print("All 15 rounds already completed.", flush=True)

start = time.time()

for rnd in range(start_round, ROUNDS + 1):
    round_start = time.time()
    local_states = []
    for owner in range(NUM_OWNERS):
        local_model = make_model()
        local_model.load_state_dict(copy.deepcopy(global_model.state_dict()))
        local_states.append(train_local(local_model, owner_loaders[owner]))
        del local_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # average the weights of all 5 owners to get the new global model
    avg_state = {}
    for key in local_states[0]:
        if local_states[0][key].is_floating_point():
            avg_state[key] = sum(s[key].float() for s in local_states) / NUM_OWNERS
        else:
            avg_state[key] = local_states[0][key].clone()
    del local_states
    global_model.load_state_dict(avg_state)
    del avg_state

    acc = evaluate(global_model)
    history.append(acc)

    atomic_save({
        "completed_round": rnd,
        "history": history,
        "model_state": global_model.state_dict(),
    }, CHECKPOINT_FILE)
    save_history(history)
    if acc >= max(history):
        atomic_save(global_model.state_dict(), BEST_FILE)

    round_minutes = (time.time() - round_start) / 60
    remaining_minutes = round_minutes * (ROUNDS - rnd)
    print(f"Round {rnd:2d}/{ROUNDS}  Test accuracy: {acc:.2f}%  "
          f"({round_minutes:.1f} min this round, "
          f"approx {remaining_minutes:.0f} min remaining)", flush=True)

# Save final result
if history:
    atomic_save(global_model.state_dict(), FINAL_FILE)
    save_history(history)
    print("\n===== FINAL RESULT =====")
    for i, acc in enumerate(history, 1):
        print(f"Round {i:2d}: {acc:.2f}%")
    print(f"\nFinal accuracy (15 rounds): {history[-1]:.2f}%")
    print(f"Best accuracy     : {max(history):.2f}% "
          f"(Round {history.index(max(history)) + 1})")
    print(f"Model saved: {FINAL_FILE}")
    print(f"Best model : {BEST_FILE}")
    print(f"History    : {HISTORY_FILE}")
