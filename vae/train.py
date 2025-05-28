"""Train VAE on MNIST."""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import VAE, vae_loss


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x.view(-1))])
    tr = datasets.MNIST("data", train=True, download=True, transform=tf)
    dl = DataLoader(tr, batch_size=128, shuffle=True)

    model = VAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(10):
        total = 0.0
        n = 0
        for x, _ in dl:
            x = x.to(device)
            recon, mu, logvar = model(x)
            loss = vae_loss(recon, x, mu, logvar) / x.size(0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
        print(f"epoch {epoch+1}  elbo -loss {total/n:.2f}")


if __name__ == "__main__":
    main()
