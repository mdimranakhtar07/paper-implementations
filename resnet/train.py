"""Train ResNet-18 on CIFAR-10."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import ResNet


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    te_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    tr = datasets.CIFAR10("data", train=True, download=True, transform=tr_tf)
    te = datasets.CIFAR10("data", train=False, download=True, transform=te_tf)
    tr_dl = DataLoader(tr, batch_size=128, shuffle=True, num_workers=2)
    te_dl = DataLoader(te, batch_size=256, num_workers=2)

    model = ResNet().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)

    for epoch in range(50):
        model.train()
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        sched.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in te_dl:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.size(0)
        print(f"epoch {epoch+1}  test acc {correct/total:.4f}  lr {sched.get_last_lr()[0]:.4f}")


if __name__ == "__main__":
    main()
