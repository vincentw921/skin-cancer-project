import pandas as pd
from torchvision import transforms
from torch.utils.data import DataLoader

import torch
from diffusers import DDIMScheduler, AutoencoderKL
from peft import LoraConfig, get_peft_model

from train_sdxl_lora import get_unet_2d_conditional_model, num_classes, cond_drop_prob, null_class

from torchmetrics.image.fid import FrechetInceptionDistance

from datasets.dataset import HAMDataset, test_image_dir, test_metadata_path, class_names
from generate_images import sample_latent_images, sample_latent_images_with_token_embeddings

import torch.nn as nn

test_df = pd.read_csv(test_metadata_path)
test_df["label"] = test_df[class_names].idxmax(axis=1)

label_mapping = {name: idx for idx, name in enumerate(class_names)}
test_df["label"] = test_df["label"].map(label_mapping)

test_dataset = HAMDataset(test_df, test_image_dir, transform=transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
]))
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

def to_uint8_0_255(x):
    # x: float tensor in [0,1], shape (N,C,H,W)
    x = x.clamp(0, 1)
    return (x * 255).to(torch.uint8)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 8 # including 'unknown' class

vae = AutoencoderKL.from_pretrained("stabilityai/sd-turbo", subfolder="vae")
vae.requires_grad_(False)
vae.to(device)
vae.eval()

model = get_unet_2d_conditional_model()
D = model.config.cross_attention_dim  # e.g. 1024

# Load the class embedding layer from the trained model
class_embed = nn.Embedding(num_classes, D).to(device)

ckpt = torch.load("/scr2/vincew/skin-cancer-project/ltd_lora_unet_epoch_1000", map_location="cpu")
model.load_state_dict(ckpt)
model.to(device)
model.eval()

noise_scheduler = DDIMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2")
noise_scheduler.set_timesteps(100, device=device)

# Sample 10 images per class and compute FID

fid = FrechetInceptionDistance(feature=2048).to(device)

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--num_samples", type=int, default=10, help="Number of samples per class")
parser.add_argument("--class_names", nargs="+", default=class_names, help="Class names to generate images for: MEL,NV,BCC,AKIEC,BKL,DF,VASC")
args = parser.parse_args()

for class_name in args.class_names:
    class_fid = FrechetInceptionDistance(feature=2048).to(device)
    for _ in range(args.num_samples):
        # latents = sample_latent_images(
        #     model,
        #     noise_scheduler,
        #     class_name=class_name,
        #     batch_size=1
        # )
        latents = sample_latent_images_with_token_embeddings(
            model,
            class_embed,
            noise_scheduler,
            class_name=class_name,
            batch_size=1
        )
        with torch.no_grad():
            latents = latents / vae.config.scaling_factor
            generated_images = vae.decode(latents).sample

        generated_images = (generated_images.clamp(-1, 1) + 1) / 2.0  # scale to [0,1]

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