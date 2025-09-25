import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import v2

from torch.utils.data import WeightedRandomSampler, default_collate
import torch.nn.functional as F
import numpy as np

# Static definitions for dataset paths and class names
training_image_dir = "/scr2/vincew/skin-cancer-project/data/images/ISIC2018_Task3_Training_Input/"
training_metadata_path = "/scr2/vincew/skin-cancer-project/data/ISIC2018_Task3_Training_GroundTruth.csv"

test_image_dir = "/scr2/vincew/skin-cancer-project/data/images/ISIC2018_Task3_Test_Input/"
test_metadata_path = "/scr2/vincew/skin-cancer-project/data/ISIC2018_Task3_Test_GroundTruth.csv"

# MEL,NV,BCC,AKIEC,BKL,DF,VASC
class_names = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

# https://arxiv.org/abs/1905.04899
cutmix_or_mixup = v2.RandomChoice([
    v2.CutMix(num_classes=len(class_names), alpha=1.0),
    v2.MixUp(num_classes=len(class_names), alpha=0.2),
    v2.Identity()
], p=[0.4, 0.4, 0.2])

def collate_fn(batch):
    return cutmix_or_mixup(*default_collate(batch))

class HAMDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_name = self.dataframe.iloc[idx]['image'] + ".jpg"
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        label = self.dataframe.iloc[idx]['label']

        if self.transform:
            image = self.transform(image)

        return image, label

def get_class_weights(dataframe, training=True, quiet=False):
    # Count how many samples per class
    class_counts = dataframe['label'].value_counts().sort_index().to_numpy()

    if not quiet:
        print(f"Samples per class for dataset {'training' if training else 'testing'}:")
        print([(f"{class_names[i]}: {count}") for i, count in enumerate(class_counts)])

    # Inverse frequency → higher weight for smaller classes
    class_weights = 1. / class_counts
    sample_weights = dataframe['label'].map(lambda x: class_weights[x])

    weights = torch.DoubleTensor(sample_weights.to_numpy())
    return weights

def get_datasets(batch_size=16, image_size=512):
    train_df = pd.read_csv(training_metadata_path)
    test_df = pd.read_csv(test_metadata_path)
    # Set labels
    train_df["label"] = train_df[class_names].idxmax(axis=1)
    test_df["label"] = test_df[class_names].idxmax(axis=1)

    # Map class name to integer index
    label_mapping = {name: idx for idx, name in enumerate(class_names)}
    train_df["label"] = train_df["label"].map(label_mapping)
    test_df["label"] = test_df["label"].map(label_mapping)
    
    train_transform = transforms.Compose([
        # ScaleAndCrop(S=(384, 512), crop_size=384),
        transforms.RandomResizedCrop((image_size, image_size), scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandAugment(num_ops=2, magnitude=7),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.5, scale=(0.05, 0.10), ratio=(0.5, 2.0)),
        transforms.Normalize(mean=[0.7635, 0.5461, 0.5705], 
                            std=[0.0896, 0.1183, 0.1329])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.7635, 0.5461, 0.5705], 
                            std=[0.0896, 0.1183, 0.1329])
    ])

    weights = get_class_weights(train_df, training=True)
    
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    samples_per_rank = len(train_df) // world_size
    sampler = WeightedRandomSampler(weights, num_samples=samples_per_rank, replacement=True)

    get_class_weights(test_df, training=False)
    train_dataset = HAMDataset(train_df, training_image_dir, transform=train_transform)
    val_dataset = HAMDataset(test_df, test_image_dir, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    return train_loader, val_loader