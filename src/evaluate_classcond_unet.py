import pandas as pd
import torch
from diffusers import DDPMScheduler, UNet2DModel

import torch.nn as nn

from torchvision import transforms
from torch.utils.data import DataLoader

from torchmetrics.image.fid import FrechetInceptionDistance

from datasets.dataset import HAMDataset, test_image_dir, test_metadata_path, class_names
from generate_images import sample_images

def to_uint8_0_255(x):
    # x: float tensor in [0,1], shape (N,C,H,W)
    x = x.clamp(0, 1)
    return (x * 255).to(torch.uint8)

# Load actual images for evaluation

test_df = pd.read_csv(test_metadata_path)
test_df["label"] = test_df[class_names].idxmax(axis=1)

label_mapping = {name: idx for idx, name in enumerate(class_names)}
test_df["label"] = test_df["label"].map(label_mapping)

test_dataset = HAMDataset(test_df, test_image_dir, transform=transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
]))

test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

device = "cuda" if torch.cuda.is_available() else "cpu"
num_classes = 8 # including 'unknown' class

# --- Load model ---
# model = UNet2DModel(
#             sample_size=64,
#             in_channels=3,   # concat class embedding planes
#             out_channels=3,                   # predict noise for RGB
#             layers_per_block=2,
#             block_out_channels=(224, 448, 672, 896),
#             num_class_embeds=num_classes
#         )

# Use pretrained openai/diffusers-ct_imagenet64 as base
model = UNet2DModel.from_pretrained("openai/diffusers-ct_imagenet64", subfolder="unet")
# Replace the class embedding layer to match our number of classes
model.class_embedding = nn.Embedding(num_classes, model.class_embedding.embedding_dim)

# Temporarily wrap with LoRA to load weights
from peft import LoraConfig, get_peft_model

unet_target_modules = [
    "class_embedding.weight",
    "conv_in",
    "conv_out",
    "conv1",
    "conv2",
    "conv_shortcut",
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
]

unet_lora_config = LoraConfig(
    r=4,
    target_modules=unet_target_modules,
)

# model = get_peft_model(model, unet_lora_config)

ckpt = torch.load("/scr2/vincew/skin-cancer-project/classcond_unet_2_epoch_1000-5000epochs.pth", map_location="cpu")
model.load_state_dict(ckpt)
model.to(device)
model.eval()

noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
# choose fewer steps for faster sampling
num_inference_steps = 1000
noise_scheduler.set_timesteps(num_inference_steps, device=device)

# Sample 10 images per class and compute FID
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fid = FrechetInceptionDistance(feature=2048).to(device)

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--num_samples", type=int, default=10, help="Number of samples per class")
parser.add_argument("--class_names", nargs="+", default=class_names, help="Class names to generate images for: MEL,NV,BCC,AKIEC,BKL,DF,VASC")
args = parser.parse_args()

for class_name in args.class_names:
    class_fid = FrechetInceptionDistance(feature=2048).to(device)
    for _ in range(args.num_samples):
        generated_images = sample_images(
            model,
            noise_scheduler,
            class_name=class_name,
            batch_size=1
        )
        # Get a real image from the test set
        class_id = label_mapping[class_name]
        real_images = []
        for images, labels in test_loader:
            for i in range(images.size(0)):
                if labels[i].item() == class_id:
                    real_images.append(images[i:i+1])
                if len(real_images) >= 1:
                    break
            if len(real_images) >= 1:
                break
        real_images = torch.cat(real_images, dim=0).to(device)

        fid.update(to_uint8_0_255(real_images).to(device), real=True)
        fid.update(to_uint8_0_255(generated_images).to(device), real=False)
        class_fid.update(to_uint8_0_255(real_images).to(device), real=True)
        class_fid.update(to_uint8_0_255(generated_images).to(device), real=False)
    class_fid_score = class_fid.compute()
    print(f"FID score for class {class_name}: {class_fid_score}")
fid_score = fid.compute()
print(f"Full FID score: {fid_score}")