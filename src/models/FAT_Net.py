import torch
from torchvision.models import resnet34, ResNet34_Weights
from torch import nn
import timm

from torch.utils.data import Dataset, DataLoader

import os
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

# ----------------------------
# Dataset
# ----------------------------

class SkinSegmentationDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        image_transform=None,
        mask_transform=None,
        return_paths=False,
    ):

        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.return_paths = return_paths
        self.samples = []

        img_dir = Path(image_dir)
        mask_dir = Path(mask_dir)

        assert img_dir.exists(), f"Image directory not found: {img_dir}"
        assert mask_dir.exists(), f"Mask directory not found: {mask_dir}"

        # Build lookup table for masks by normalized stem
        mask_lookup = {}
        for mask_path in mask_dir.iterdir():
            if not mask_path.is_file():
                continue
            key = self._normalize_mask_stem(mask_path.stem)
            mask_lookup[key] = mask_path

        # Match each image with its mask
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file():
                continue

            if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
                continue
            
            # Skip superpixel images if they exist, as they are not part of the original datasets
            if img_path.stem.endswith("superpixels"):
                continue

            img_key = img_path.stem
            if img_key in mask_lookup:
                self.samples.append((str(img_path), str(mask_lookup[img_key])))
            else:
                print(f"Warning: no mask found for image {img_path.name}")

        if len(self.samples) == 0:
            raise ValueError("No image-mask pairs found.")

    def _normalize_mask_stem(self, stem):
        # Handles names like:
        # ISIC_0000000_segmentation -> ISIC_0000000
        # ISIC_0000000_Segmentation -> ISIC_0000000
        # ISIC_0000000 -> ISIC_0000000
        if stem.endswith("_segmentation"):
            return stem[:-13]
        elif stem.endswith("_Segmentation"):
            return stem[:-13]
        return stem

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.image_transform is not None:
            image = self.image_transform(image)
        else:
            image = transforms.ToTensor()(image)

        if self.mask_transform is not None:
            mask = self.mask_transform(mask)
        else:
            mask = transforms.ToTensor()(mask)

        # Convert mask to binary: 0 or 1
        mask = (mask > 0.5).float()

        if self.return_paths:
            return image, mask, img_path, mask_path
        return image, mask

def get_transforms(image_size=512):
    image_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),
    ])

    return image_transform, mask_transform

def get_datasets(image_size):
    training_data_dir = "/scr2/vincew/skin-cancer-project/segmentation/combined_training_dataset"
    training_label_dir = "/scr2/vincew/skin-cancer-project/segmentation/combined_training_labels"
    
    testing_data_dir = "/scr2/vincew/skin-cancer-project/segmentation/combined_test_dataset"
    testing_label_dir = "/scr2/vincew/skin-cancer-project/segmentation/combined_test_labels"
    
    validate_data_dir = "/scr2/vincew/skin-cancer-project/segmentation/combined_validation_dataset"
    validate_label_dir = "/scr2/vincew/skin-cancer-project/segmentation/combined_validation_labels"


    train_transform, mask_transform = get_transforms(image_size)

    train_dataset = SkinSegmentationDataset(training_data_dir, training_label_dir, image_transform=train_transform, mask_transform=mask_transform)
    test_dataset = SkinSegmentationDataset(testing_data_dir, testing_label_dir, image_transform=train_transform, mask_transform=mask_transform)
    validate_dataset = SkinSegmentationDataset(validate_data_dir, validate_label_dir, image_transform=train_transform, mask_transform=mask_transform)

    train_loader = DataLoader(train_dataset, batch_size=16, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=16, num_workers=4)
    validate_loader = DataLoader(validate_dataset, batch_size=16, num_workers=4)

    return train_loader, test_loader, validate_loader

# ----------------------------
# Losses / Metrics
# ----------------------------

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        probs = probs.contiguous().view(probs.size(0), -1)
        targets = targets.contiguous().view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        denom = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        dice = self.dice(logits, targets)
        return self.bce_weight * bce + self.dice_weight * dice
    
# ----------------------------
# Model
# ----------------------------

class FAMBlock(nn.Module):
    def __init__(self, channels):
        super(FAMBlock, self).__init__()

        self.conv3 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)

        self.relu3 = nn.ReLU(inplace=True)
        self.relu1 = nn.ReLU(inplace=True)

    def forward(self, x):
        x3 = self.conv3(x)
        x3 = self.relu3(x3)
        x1 = self.conv1(x)
        x1 = self.relu1(x1)
        out = x3 + x1

        return out


class DecoderBottleneckLayer(nn.Module):
    def __init__(self, in_channels, n_filters, use_transpose=True):
        super(DecoderBottleneckLayer, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, in_channels // 4, 1)
        self.norm1 = nn.BatchNorm2d(in_channels // 4)
        self.relu1 = nn.ReLU(inplace=True)

        if use_transpose:
            self.up = nn.Sequential(
                nn.ConvTranspose2d(
                    in_channels // 4, in_channels // 4, 3, stride=2, padding=1, output_padding=1
                ),
                nn.BatchNorm2d(in_channels // 4),
                nn.ReLU(inplace=True)
            )
        else:
            self.up = nn.Upsample(scale_factor=2, align_corners=True, mode="bilinear")

        self.conv3 = nn.Conv2d(in_channels // 4, n_filters, 1)
        self.norm3 = nn.BatchNorm2d(n_filters)
        self.relu3 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.up(x)
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.relu3(x)
        return x


class SEBlock(nn.Module):
    def __init__(self, channel, r=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // r, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // r, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze
        y = self.avg_pool(x).view(b, c)
        # Excitation
        y = self.fc(y).view(b, c, 1, 1)
        # Fusion
        y = torch.mul(x, y)
        return y


class FAT_Net(nn.Module):
    def __init__(self, n_channels=3, n_classes=1):
        super(FAT_Net, self).__init__()

        # transformer = torch.hub.load('facebookresearch/deit:main', 'deit_tiny_distilled_patch16_224', pretrained=True)
        transformer = timm.create_model(
            'deit_tiny_distilled_patch16_224',
            pretrained=True
        )
        resnet = resnet34(weights=ResNet34_Weights.DEFAULT)

        self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        self.patch_embed = transformer.patch_embed
        self.transformers = nn.ModuleList(
            [transformer.blocks[i] for i in range(12)]
        )

        self.conv_seq_img = nn.Conv2d(in_channels=192, out_channels=512, kernel_size=1, padding=0)
        self.se = SEBlock(channel=1024)
        self.conv2d = nn.Conv2d(in_channels=1024, out_channels=512, kernel_size=1, padding=0)

        self.FAMBlock1 = FAMBlock(channels=64)
        self.FAMBlock2 = FAMBlock(channels=128)
        self.FAMBlock3 = FAMBlock(channels=256)
        self.FAM1 = nn.ModuleList([self.FAMBlock1 for i in range(6)])
        self.FAM2 = nn.ModuleList([self.FAMBlock2 for i in range(4)])
        self.FAM3 = nn.ModuleList([self.FAMBlock3 for i in range(2)])

        filters = [64, 128, 256, 512]
        self.decoder4 = DecoderBottleneckLayer(filters[3], filters[2])
        self.decoder3 = DecoderBottleneckLayer(filters[2], filters[1])
        self.decoder2 = DecoderBottleneckLayer(filters[1], filters[0])
        self.decoder1 = DecoderBottleneckLayer(filters[0], filters[0])

        self.final_conv1 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.final_relu1 = nn.ReLU(inplace=True)
        self.final_conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.final_relu2 = nn.ReLU(inplace=True)
        self.final_conv3 = nn.Conv2d(32, n_classes, 3, padding=1)


    def forward(self, x):
        b, c, h, w = x.shape

        e0 = self.firstconv(x)
        e0 = self.firstbn(e0)
        e0 = self.firstrelu(e0)

        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        feature_cnn = self.encoder4(e3)

        emb = self.patch_embed(x)
        for i in range(12):
            emb = self.transformers[i](emb)
        feature_tf = emb.permute(0, 2, 1)
        feature_tf = feature_tf.view(b, 192, 14, 14)
        feature_tf = self.conv_seq_img(feature_tf)

        feature_cat = torch.cat((feature_cnn, feature_tf), dim=1)
        feature_att = self.se(feature_cat)
        feature_out = self.conv2d(feature_att)

        for i in range(2):
            e3 = self.FAM3[i](e3)
        for i in range(4):
            e2 = self.FAM2[i](e2)
        for i in range(6):
            e1 = self.FAM1[i](e1)
        d4 = self.decoder4(feature_out) + e3
        d3 = self.decoder3(d4) + e2
        d2 = self.decoder2(d3) + e1

        out1 = self.final_conv1(d2)
        out1 = self.final_relu1(out1)
        out = self.final_conv2(out1)
        out = self.final_relu2(out)
        out = self.final_conv3(out)

        return out

    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(torch.load(path))