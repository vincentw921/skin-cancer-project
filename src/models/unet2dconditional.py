# train_sdxl_lora.py
import torch
import torch.nn as nn

from torchvision import transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader

from diffusers import AutoencoderKL, UNet2DConditionModel, DDIMScheduler

from accelerate import Accelerator

from peft import LoraConfig, PeftModel
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image

import os
import json

from ham10000_dataset.dataset import get_class_weights, get_dataframes, training_image_dir, test_image_dir, class_names

num_classes = len(class_names) + 1  # +1 for 'unknown' class
null_class = num_classes - 1
cond_drop_prob = 0.1 # Hyperparameter: Probability of dropping condition for Classifier Free Guidance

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

def get_datasets(batch_size, image_size):
    train_df, test_df, _ = get_dataframes()
    
    train_transform = transforms.Compose([
            transforms.RandomResizedCrop((image_size, image_size), scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
    ])
    
    test_transform = transforms.Compose([
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
    ])
    
    weights = get_class_weights(train_df, training=True)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_df), replacement=True)
    
    train_dataset = HAMDataset(train_df, training_image_dir, transform=train_transform)
    test_dataset = HAMDataset(test_df, test_image_dir, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    return train_loader, test_loader

class UNet2DConditionalDiffuser(nn.Module):
    """

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    pretrained : bool
        Load pretrained DINOv2 backbone weights.
    model_ckpt : str
        HF model id (e.g., 'dinov3-vit7b16-pretrain-lvd1689m' or 'facebook/dinov3-vit7b16-pretrain-lvd1689m'
        ImageNet1k-head variant if you want to start from a pretrained head).
    freeze_backbone : bool
        If True, freezes all transformer layers and only trains the classifier head.
    dropout : float
        Extra dropout before the final classifier head.
    """

    def __init__(
        self,
        image_size: int = 64,
    ):
        super().__init__()
        
        model_ckpt = "stabilityai/sd-turbo"
        
        self.num_classes = num_classes
        self.image_size = image_size
        self.model_ckpt = model_ckpt

        model = UNet2DConditionModel.from_pretrained("stabilityai/sd-turbo", subfolder="unet")
        
        # Freeze all parameters
        for param in model.parameters():
            param.requires_grad = False
        
        # LoRA parameters
        unet_target_modules = [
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
            r=8, # Hyperparameter: Rank of LoRA
            target_modules=unet_target_modules,
        )

        model.add_adapter(unet_lora_config)
        model.set_adapter("default")
        self.model = model
        
        D = model.config.cross_attention_dim  # e.g. 1024
        self.class_embed = nn.Embedding(num_classes, D)
        
        self.noise_scheduler = DDIMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2")
        
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-turbo", subfolder="vae")
        vae.requires_grad_(False)
        self.vae = vae
    
    @property
    def device(self):
        return next(self.model.parameters()).device
    
    # Convert class ID to embed
    def class_encoder_hidden_states(self, class_ids: torch.LongTensor):
        # class_ids: [B]
        x = self.class_embed(class_ids)        # [B, D]
        x = x.unsqueeze(1)               # [B, 1, D]
        return x
    
    def convert_image_to_latents(self, x):
        with torch.no_grad():
            latents = self.vae.encode(x).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        
        return latents

    def forward(self, latents, timesteps, y):
        # Encode class labels to get conditioning embeddings
        encoder_hidden_states = self.class_encoder_hidden_states(y).to(latents.dtype)  # [B,K,D] in fp16
        return self.model(latents, timesteps, encoder_hidden_states=encoder_hidden_states)
    
    @torch.no_grad()
    def generate_images(self,
                    class_name: str,
                    batch_size: int = 8,
                    scale: float = 3.0
    ):
        self.eval()
        
        device = self.device
        
        # Handle PEFT-wrapped models (PeftModel) and plain diffusers models
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        cfg = getattr(base, "config", None)
        
        # Pull shape info from config when available
        in_channels = cfg.in_channels if cfg is not None and hasattr(cfg, "in_channels") else 3
        sample_size  = cfg.sample_size  if cfg is not None and hasattr(cfg, "sample_size")  else base.sample_size

        # Start from pure Gaussian noise
        latents = torch.randn(batch_size, in_channels, sample_size, sample_size, device=device)

        # Convert string class name to label ids
        # labels_cond = make_label_ids(batch_size, class_name, device)
        class_id = class_names.index(class_name)
        y = torch.full((batch_size,), class_id, dtype=torch.long, device=device)
        y_null = torch.full((batch_size,), num_classes - 1, device=device, dtype=torch.long)

        for t in self.noise_scheduler.timesteps:
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

            # Predict noise for cond & uncond for CFG
            eps_cond = self.forward(latents, t_batch, y).sample
            eps_uncond = self.forward(latents, t_batch, y_null).sample  # 'unknown' class
            eps = eps_uncond + scale * (eps_cond - eps_uncond)
            
            # DDPM update step
            step_out = self.noise_scheduler.step(eps, t, latents)
            latents = step_out.prev_sample
        
        latents = latents / self.vae.config.scaling_factor
        generated_images = self.vae.decode(latents).sample
        generated_images = (generated_images.clamp(-1, 1) + 1) / 2.0  # scale to [0,1]

        return generated_images

    def save_model(self, path: str, save_lora: bool = True):
        """
        Save the model.

        Parameters
        ----------
        path : str
            Output directory.
        save_lora : bool
            If True, save LoRA adapter checkpoint only.
            If False, save merged/fused UNet without LoRA adapters.
        """
        os.makedirs(path, exist_ok=True)

        metadata = {
            "num_classes": self.num_classes,
            "null_class_id": self.null_class_id,
            "image_size": self.image_size,
            "model_ckpt": self.model_ckpt,
            "has_lora": bool(save_lora),
        }

        with open(os.path.join(path, "model_meta.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        # save scheduler config
        self.noise_scheduler.save_pretrained(os.path.join(path, "scheduler"))

        # save class embedding separately
        torch.save(self.class_embed.state_dict(), os.path.join(path, "class_embed.pt"))

        if save_lora:
            # Save only adapter weights
            lora_sd = get_peft_model_state_dict(self.model)
            torch.save(lora_sd, os.path.join(path, "lora.pt"))

            # Save UNet config so reconstruction is easy
            self.model.config.save_pretrained(os.path.join(path, "unet_config"))
        else:
            # Save a fused / merged model without LoRA adapters if possible
            if hasattr(self.model, "merge_and_unload"):
                merged_model = self.model.merge_and_unload()
                merged_model.save_pretrained(os.path.join(path, "unet"))
            elif hasattr(self.model, "fuse_lora"):
                # some diffusers versions provide fuse_lora
                self.model.fuse_lora(adapter_names=["default"])
                self.model.save_pretrained(os.path.join(path, "unet"))
            else:
                raise RuntimeError(
                    "This diffusers/peft version does not expose merge_and_unload() "
                    "or fuse_lora(). Cannot save a merged final model."
                )
        
    @classmethod
    def load_model(
        cls,
        path: str,
        keep_lora: bool = True,
        device: str | torch.device | None = None,
    ) -> "UNet2DConditionalDiffuser":
        """
        Load a saved checkpoint.

        Parameters
        ----------
        path : str
            Checkpoint directory.
        keep_lora : bool
            Only relevant if checkpoint has LoRA weights.
            - True: keep LoRA adapters attached
            - False: load LoRA and then merge/fuse them away if possible
        device : optional
            Device to move the model to.
        """
        meta_path = os.path.join(path, "model_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing metadata file: {meta_path}")

        with open(meta_path, "r") as f:
            metadata = json.load(f)

        num_classes = metadata["num_classes"]
        image_size = metadata["image_size"]
        model_ckpt = metadata["model_ckpt"]
        has_lora = metadata["has_lora"]

        obj = cls(image_size=image_size)

        # overwrite in case constructor default changes later
        obj.model_ckpt = model_ckpt
        obj.null_class_id = metadata.get("null_class_id", num_classes)

        # reload scheduler
        obj.noise_scheduler = DDIMScheduler.from_pretrained(os.path.join(path, "scheduler"))

        # reload class embedding
        class_embed_sd = torch.load(os.path.join(path, "class_embed.pt"), map_location="cpu")
        obj.class_embed.load_state_dict(class_embed_sd)

        if has_lora:
            # rebuild fresh base UNet with adapter structure
            base_model = UNet2DConditionModel.from_pretrained(model_ckpt, subfolder="unet")

            for param in base_model.parameters():
                param.requires_grad = False

            unet_target_modules = [
                "to_q",
                "to_k",
                "to_v",
                "to_out.0",
                "conv_in",
                "conv_out",
                "conv1",
                "conv2",
                "conv_shortcut",
            ]

            unet_lora_config = LoraConfig(
                r=8,
                target_modules=unet_target_modules,
            )

            base_model.add_adapter(unet_lora_config)
            base_model.set_adapter("default")

            lora_sd = torch.load(os.path.join(path, "lora.pt"), map_location="cpu")
            set_peft_model_state_dict(base_model, lora_sd, adapter_name="default")

            if not keep_lora:
                if hasattr(base_model, "merge_and_unload"):
                    base_model = base_model.merge_and_unload()
                elif hasattr(base_model, "fuse_lora"):
                    base_model.fuse_lora(adapter_names=["default"])
                else:
                    raise RuntimeError(
                        "Loaded LoRA checkpoint, but this version cannot merge/fuse adapters."
                    )

            obj.model = base_model
        else:
            # final merged model
            obj.model = UNet2DConditionModel.from_pretrained(os.path.join(path, "unet"))

        if device is not None:
            obj.to(device)

        return obj
            
    
    def get_optimizer_scheduler(self):
        initial_lr = 1e-4 # Hyperparameter: Initial learning rate
        optimizer = torch.optim.Adam(list(self.model.parameters()) + list(self.class_embed.parameters()), lr=initial_lr)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.get_train_parameters()["epochs"])
        initial_lr = 1e-4 # Hyperparameter: Initial learning rate

        return optimizer, lr_scheduler
    
    def get_train_parameters(self):
        training_params = {
            "batch_size": 2,
            "epochs": 5000,
            "image_size": self.image_size,
        }
        return training_params

    def get_datasets(self):
        return get_datasets(2, self.image_size)
    
    
def train_main(model, save_dir = "", log_file = ""):
    accelerator = Accelerator(mixed_precision="no")

    train_loader, test_loader = model.get_datasets()
    
    log_file = open(log_file, "a")

    n_epochs = 5000 # Total number of epochs for training

    optimizer, lr_scheduler = model.get_optimizer_scheduler()

    model, optimizer, train_loader = accelerator.prepare(
        model, optimizer, train_loader
    )

    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)

    loss_fn = nn.MSELoss()
    
    for epoch in range(n_epochs):
        running_loss = 0
        for x, y in train_loader:
            x = x.to(accelerator.device, non_blocking=True)
            y = y.to(accelerator.device, non_blocking=True, dtype=torch.long)
            
            # Classifier Free Guidance: Randomly replace some labels with 'unknown' class
            mask = torch.rand(y.shape, device=accelerator.device) < cond_drop_prob
            y = torch.where(mask, torch.full_like(y, null_class), y)
            
            # Encode images to latents using the VAE encoder
            latents = model.convert_image_to_latents(x)
            
            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(0, model.noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
            noisy_latents = model.noise_scheduler.add_noise(latents, noise, timesteps)
            
            noisy_latents = noisy_latents.to(accelerator.device)

            # Get the model prediction
            pred = model(noisy_latents, timesteps, y).sample
            
            # Calculate the loss
            loss = loss_fn(pred, noise)  # How close is the output to the noise
            
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0) # Gradient clipping
            
            running_loss += loss.item()
            
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        
        lr_scheduler.step()
        accelerator.print(f"[epoch {epoch}] done: loss {running_loss:.4f}", file=log_file)
        accelerator.print(f"[epoch {epoch}] done: lr {lr_scheduler.get_last_lr()[0]:.6f}", file=log_file, flush=True)
        
        # Save every 1000 epochs
        if (epoch + 1) % 500 == 0:
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)

                unwrapped.save_model(save_dir + f"ltd_classcond_unet_epoch_{epoch+1}-5000epochs.pth")
                
    # Save the model checkpoint
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)

        # Save final model without LoRA adapters
        unwrapped.save_model(save_dir + "ltd_classcond_unet_epoch_last-5000epochs.pth", save_lora=False)

def generate_main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    ckpt = torch.load("/scr2/vincew/skin-cancer-project/classcond_unet_epoch_3000-5000epochs.pth", map_location="cpu")
    model = UNet2DConditionalDiffuser.load_model(ckpt)
    model.to(device)
    model.eval()
    
    class_name = "MEL"  # any of: "MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"
    with torch.no_grad():
        imgs = model.generate_images(
            class_name,   # any of: "MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"
            batch_size=8
        )
    
    save_image(imgs, f"samples_{class_name}.png", nrow=4)
    print(f"Saved samples to samples_{class_name}.png")