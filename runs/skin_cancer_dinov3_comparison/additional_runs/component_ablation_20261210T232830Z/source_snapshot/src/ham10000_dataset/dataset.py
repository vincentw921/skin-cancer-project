import os
import pandas as pd
import torch
from torchvision.transforms import v2
import torch.nn.functional as F

from torch.utils.data import default_collate

# Static definitions for dataset paths and class names
training_image_dir = "/scr2/vincew/skin-cancer-project/data/images/ISIC2018_Task3_Training_Input/"
test_image_dir = "/scr2/vincew/skin-cancer-project/data/images/ISIC2018_Task3_Test_Input/"
valid_image_dir = "/scr2/vincew/skin-cancer-project/data/images/ISIC2018_Task3_Validation_Input/"

training_metadata_path = "/scr2/vincew/skin-cancer-project/data/ISIC2018_Task3_Training_GroundTruth.csv"
test_metadata_path = "/scr2/vincew/skin-cancer-project/data/ISIC2018_Task3_Test_GroundTruth.csv"
validation_metadata_path = "/scr2/vincew/skin-cancer-project/data/ISIC2018_Task3_Validation_GroundTruth.csv"

# MEL,NV,BCC,AKIEC,BKL,DF,VASC
class_names = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]  # UNK is for unknown class in test set
label_mapping = {name: idx for idx, name in enumerate(class_names)}

# https://arxiv.org/abs/1905.04899

# Convert integer label into 1 hot encoded label
class OneHotIdentity(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, images, labels):
        labels = F.one_hot(labels, num_classes=self.num_classes).float()
        return images, labels

cutmix_or_mixup = v2.RandomChoice([
    v2.CutMix(num_classes=len(class_names), alpha=1.0),
    v2.MixUp(num_classes=len(class_names), alpha=0.2),
    OneHotIdentity(num_classes=len(class_names))
], p=[0.4, 0.4, 0.2])

onehot = OneHotIdentity(num_classes=len(class_names))

def train_collate_fn(batch):
    return cutmix_or_mixup(*default_collate(batch))

def test_collate_fn(batch):
    return onehot(*default_collate(batch))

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

def get_dataframes():
    train_df = pd.read_csv(training_metadata_path)
    test_df = pd.read_csv(test_metadata_path)
    valid_df = pd.read_csv(validation_metadata_path)
    # Set labels
    train_df["label"] = train_df[class_names].idxmax(axis=1)
    test_df["label"] = test_df[class_names].idxmax(axis=1)
    valid_df["label"] = valid_df[class_names].idxmax(axis=1)

    # Map class name to integer index
    train_df["label"] = train_df["label"].map(label_mapping)
    test_df["label"] = test_df["label"].map(label_mapping)
    valid_df["label"] = valid_df["label"].map(label_mapping)
    
    return train_df, test_df, valid_df

def resplit_data(train_df, test_df = None):
    # Combine train and test dataframes
    if test_df is None:
        combined_df = train_df
    else:
        combined_df = pd.concat([train_df, test_df], ignore_index=True)

    # Shuffle the combined dataframe
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Recompute train, test, validation splits based on the new combined dataframe
    # 70% train, 10% validation, 20% test
    train_size = int(0.7 * len(combined_df))
    valid_size = int(0.1 * len(combined_df))
    
    new_train_df = combined_df[:train_size]
    new_valid_df = combined_df[train_size:train_size + valid_size]
    new_test_df = combined_df[train_size + valid_size:]
    
    return new_train_df, new_valid_df, new_test_df