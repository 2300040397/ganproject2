import os
import glob
import zipfile
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import transforms
from torchvision.utils import make_grid
from torch.utils.data import Dataset, DataLoader

# =========================
# CONFIG
# =========================
ZIP_PATH = "archive.zip"  # optional
DATA_PATH = "data/signatures"
IMG_SIZE = 64
BATCH_SIZE = 64
LATENT_DIM = 100
EPOCHS = 50   # reduce for testing

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# UNZIP DATA (optional)
# =========================
if os.path.exists(ZIP_PATH) and not os.path.exists(DATA_PATH):
    os.makedirs(DATA_PATH, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall(DATA_PATH)
    print("Dataset Extracted")

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# =========================
# DATASET
# =========================
class SignatureDataset(Dataset):
    def __init__(self, folder):
        self.images = glob.glob(folder + "/**/*.png", recursive=True) + \
                      glob.glob(folder + "/**/*.jpg", recursive=True)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("L")
        return transform(img)

dataset = SignatureDataset(DATA_PATH)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

print("Total Images:", len(dataset))

# =========================
# GENERATOR
# =========================
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_DIM, 256 * 4 * 4)

        self.conv = nn.Sequential(
            nn.ConvTranspose2d(256,128,4,2,1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128,64,4,2,1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64,32,4,2,1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            nn.ConvTranspose2d(32,1,4,2,1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1,256,4,4)
        return self.conv(x)

# =========================
# DISCRIMINATOR
# =========================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1,32,4,2,1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(32,64,4,2,1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64,128,4,2,1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128,256,4,2,1),
            nn.LeakyReLU(0.2),

            nn.Flatten(),
            nn.Linear(256*4*4,1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

# =========================
# INIT MODELS
# =========================
G = Generator().to(device)
D = Discriminator().to(device)

criterion = nn.BCELoss()

opt_G = optim.Adam(G.parameters(), lr=0.0002, betas=(0.5,0.999))
opt_D = optim.Adam(D.parameters(), lr=0.0002, betas=(0.5,0.999))

# =========================
# TRAINING LOOP
# =========================
for epoch in range(EPOCHS):

    for real in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):

        real = real.to(device)
        b_size = real.size(0)

        real_label = torch.ones(b_size,1).to(device) * 0.9
        fake_label = torch.zeros(b_size,1).to(device)

        # ---- Train Discriminator ----
        noise = torch.randn(b_size, LATENT_DIM).to(device)
        fake = G(noise)

        D_loss = criterion(D(real), real_label) + \
                 criterion(D(fake.detach()), fake_label)

        opt_D.zero_grad()
        D_loss.backward()
        opt_D.step()

        # ---- Train Generator ----
        noise = torch.randn(b_size, LATENT_DIM).to(device)
        fake = G(noise)

        G_loss = criterion(D(fake), real_label)

        opt_G.zero_grad()
        G_loss.backward()
        opt_G.step()

    print(f"Epoch {epoch+1} Completed | D Loss: {D_loss.item():.4f} | G Loss: {G_loss.item():.4f}")

# =========================
# GENERATE IMAGES
# =========================
def generate_signatures():
    G.eval()

    noise = torch.randn(25, LATENT_DIM).to(device)

    with torch.no_grad():
        fake = G(noise).cpu()

    grid = make_grid(fake, nrow=5, normalize=True)

    plt.figure(figsize=(8,8))
    plt.imshow(grid.permute(1,2,0))
    plt.axis("off")
    plt.show()

generate_signatures()