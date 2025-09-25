import os

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from PIL import Image

training_image_dir = "./ISIC2018_Task3_Training_Input/"

transform = transforms.ToTensor()


class FlatImageDataset(Dataset):
    def __init__(self, img_path, transform=None):
        for root, _, files in os.walk(img_path):
            self.img_paths = [os.path.join(root, f) for f in files if f.endswith('.jpg')]
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # Always load as RGB so C=3
        img = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img

loader = DataLoader(FlatImageDataset(training_image_dir, transform=transform), batch_size=64, shuffle=False, num_workers=4)

mean = 0.
std = 0.
nb_samples = 0.

for data in loader:
    # data shape: (B, C, H, W)
    batch_samples = data.size(0)
    data = data.view(batch_samples, data.size(1), -1)  # (B, C, H*W)
    
    mean += data.mean(2).sum(0)   # sum over batch pixels
    std  += data.std(2).sum(0)
    nb_samples += batch_samples

mean /= nb_samples
std /= nb_samples

print("Mean:", mean)
print("Std:", std)
