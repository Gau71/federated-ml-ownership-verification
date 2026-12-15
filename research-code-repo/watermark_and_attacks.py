# Watermark embedding and attack tests on the trained FedAvg model
import copy, hashlib, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms, models

SEED = 123
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, flush=True)

MEAN = (0.4914, 0.4822, 0.4465); STD = (0.2470, 0.2435, 0.2616)
test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
train_set = datasets.CIFAR10(root="./data", train=True, download=False, transform=test_tf)
test_set = datasets.CIFAR10(root="./data", train=False, download=False, transform=test_tf)
test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

def build_model():
    m = models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m.to(device)

# Trigger sets: 100 per owner, 5x5 patch, seed 123, from test set, no overlap
PATCH = {0: ((0, 0), (1, 0, 0)), 1: ((0, 27), (0, 1, 0)), 2: ((27, 0), (0, 0, 1)),
         3: ((27, 27), (1, 1, 0)), 4: ((13, 13), (1, 0, 1))}
rng = random.Random(SEED)
idx = list(range(len(test_set))); rng.shuffle(idx)
owner_idx = {o: idx[o*100:(o+1)*100] for o in range(5)}

def make_triggers(owner):
    (y, x), color = PATCH[owner]
    imgs = []
    for i in owner_idx[owner]:
        img, _ = test_set[i]
        img = img.clone()
        for c in range(3):
            img[c, y:y+5, x:x+5] = (color[c] - MEAN[c]) / STD[c]
        imgs.append(img)
    return torch.stack(imgs)

triggers = {o: make_triggers(o) for o in range(5)}
for o in range(5):
    h = hashlib.sha256(triggers[o].numpy().tobytes()).hexdigest()
    print(f"Owner {o} trigger SHA-256: {h}")

@torch.no_grad()
def clean_acc(model):
    model.eval(); correct = 0
    for x, y in test_loader:
        correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
    return 100.0 * correct / len(test_set)

@torch.no_grad()
def trigger_acc(model):
    model.eval(); out = {}
    for o in range(5):
        preds = []
        for i in range(0, 100, 50):
            preds.append(model(triggers[o][i:i+50].to(device)).argmax(1).cpu())
        out[o] = 100.0 * (torch.cat(preds) == o).float().mean().item()
    return out

def report(tag, model):
    ca = clean_acc(model); ta = trigger_acc(model)
    avg = sum(ta.values()) / 5
    print(f"{tag}: clean {ca:.2f}% | triggers " +
          " ".join(f"O{o}={ta[o]:.0f}%" for o in range(5)) + f" | avg {avg:.1f}%", flush=True)
    return ca, ta, avg

# Load the best federated model
model = build_model()
model.load_state_dict(torch.load("fedavg_global_best15.pth", map_location=device))
report("Before watermark", model)

# Watermark embedding: 500 triggers + 5000 replay images, lr 0.001, 10 epochs
replay_idx = list(range(len(train_set)))[:5000]
replay_x = torch.stack([train_set[i][0] for i in replay_idx])
replay_y = torch.tensor([train_set[i][1] for i in replay_idx])
trig_x = torch.cat([triggers[o] for o in range(5)])
trig_y = torch.cat([torch.full((100,), o) for o in range(5)])
# repeat triggers 4x so they are not drowned by replay data
emb_x = torch.cat([replay_x, trig_x.repeat(4, 1, 1, 1)])
emb_y = torch.cat([replay_y, trig_y.repeat(4)])
emb_loader = DataLoader(TensorDataset(emb_x, emb_y), batch_size=128, shuffle=True)
opt = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
crit = nn.CrossEntropyLoss()
for epoch in range(10):
    model.train()
    for x, y in emb_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
    print(f"Embedding epoch {epoch+1}/10 done", flush=True)
report("After watermark", model)
torch.save(model.state_dict(), "watermarked_model15.pth")
print("Saved watermarked_model15.pth", flush=True)

# Attack 1: fine-tuning on clean data (10k images, 5 epochs, lr 0.01)
ft = copy.deepcopy(model)
ft_loader = DataLoader(Subset(train_set, list(range(10000))), batch_size=128, shuffle=True)
opt = optim.SGD(ft.parameters(), lr=0.01, momentum=0.9)
for epoch in range(5):
    ft.train()
    for x, y in ft_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(); loss = crit(ft(x), y); loss.backward(); opt.step()
report("After fine-tuning", ft)

# Attack 2: magnitude pruning 20/40/60%
for pct in (20, 40, 60):
    pr = copy.deepcopy(model)
    with torch.no_grad():
        for p in pr.parameters():
            if p.dim() > 1:
                thr = torch.quantile(p.abs().flatten().float(), pct / 100.0)
                p[p.abs() < thr] = 0
    report(f"After pruning {pct}%", pr)

# Attack 3: weight quantization 8-bit / 4-bit (per-tensor uniform)
for bits in (8, 4):
    q = copy.deepcopy(model)
    levels = 2 ** bits - 1
    with torch.no_grad():
        for p in q.parameters():
            if p.dim() > 1:
                mn, mx = p.min(), p.max()
                if mx > mn:
                    p.copy_(torch.round((p - mn) / (mx - mn) * levels) / levels * (mx - mn) + mn)
    report(f"After compression {bits}-bit", q)

print("All done.")
