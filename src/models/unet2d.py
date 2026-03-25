# train_sdxl_lora.py
import torch
import torch.nn as nn

from torchvision import transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader

from diffusers import UNet2DModel, DDPMScheduler

from accelerate import Accelerator

from peft import LoraConfig, get_peft_model, PeftModel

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

class UNet2DDiffuser(nn.Module):
    """
    Plug-and-play classifier around Hugging Face DINOv2 ViT-B/16.

    - Expects input: float tensor of shape (B, 3, H, W), range either [0,1] or [0,255].
    - Returns raw logits of shape (B, num_classes).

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
        
        model_ckpt = "openai/diffusers-ct_imagenet64"
        
        self.num_classes = num_classes
        self.image_size = image_size
        self.model_ckpt = model_ckpt

        model = UNet2DModel.from_pretrained("openai/diffusers-ct_imagenet64", subfolder="unet")
        
        model.class_embedding = nn.Embedding(num_classes, model.class_embedding.embedding_dim)
        
        # LoRA parameters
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
            r=8, # Hyperparameter: Rank of LoRA
            target_modules=unet_target_modules,
        )

        model = get_peft_model(model, unet_lora_config)

        self.model = model
        
        self.noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    
    @property
    def device(self):
        return next(self.model.parameters()).device

    def forward(self, x, timesteps, y):
        return self.model(x, timesteps, y)
    
    @torch.no_grad()
    def generate_images(self,
                    class_name: str,
                    device,
                    batch_size: int = 8,
                    scale: float = 3.0
    ):

        # Start from pure Gaussian noise
        x = torch.randn(batch_size, 3, self.image_size, self.image_size, device=device)

        # Convert string class name to label ids
        # labels_cond = make_label_ids(batch_size, class_name, device)
        class_id = class_names.index(class_name)
        y = torch.full((batch_size,), class_id, dtype=torch.long, device=device)
        y_null = torch.full((batch_size,), num_classes - 1, device=device, dtype=torch.long)

        for t in self.noise_scheduler.timesteps:
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

            # Predict noise for cond & uncond for CFG
            eps_cond = self.forward(x, t_batch, y).sample
            eps_uncond = self.forward(x, t_batch, y_null).sample  # 'unknown' class
            eps = eps_uncond + scale * (eps_cond - eps_uncond)
            
            # DDPM update step
            step_out = self.noise_scheduler.step(eps, t, x)
            x = step_out.prev_sample

        # Map from [-1, 1] to [0, 1] for saving images
        x = (x.clamp(-1, 1) + 1) / 2.0
        return x

    def save_model(self, path: str, save_lora: bool = True):
        """
        Save the model.
        
        If using accelerate, make sure to do the following:
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            inner_model = unwrapped.model
        

        Parameters
        ----------
        path : str
            Output directory.
        save_lora : bool
            If True, save LoRA adapter checkpoint only (good for intermediate checkpoints).
            If False, save fully merged UNet with no LoRA wrappers (good for final model).
        """
        os.makedirs(path, exist_ok=True)

        metadata = {
            "num_classes": self.num_classes,
            "image_size": self.image_size,
            "model_ckpt": self.model_ckpt,
            "has_lora": bool(save_lora),
        }

        with open(os.path.join(path, "model_meta.json"), "w") as f:
            json.dump(metadata, f, indent=2)
            
        inner_model = self.model
        if hasattr(inner_model, "_orig_mod"):
            inner_model = inner_model._orig_mod
            
        self.noise_scheduler.save_pretrained(os.path.join(path, "scheduler"))

        if save_lora:
            # Saves adapter_config.json + adapter_model.safetensors/bin
            inner_model.save_pretrained(path)
        else:
            # Merge LoRA into base weights and save plain diffusers UNet
            if isinstance(inner_model, PeftModel):
                merged_model = inner_model.merge_and_unload()
            else:
                merged_model = inner_model
            merged_model.save_pretrained(path)

        
    @classmethod
    def load_model(cls, path: str, keep_lora: bool = True,
        device: str | torch.device | None = None,) -> "UNet2DDiffuser":
        """
        Load a saved checkpoint.

        Parameters
        ----------
        path : str
            Checkpoint directory.
        keep_lora : bool
            Only relevant if the checkpoint was saved with save_lora=True.
            - True: return a PeftModel with LoRA adapters attached
            - False: load adapters and immediately merge them away
        device : optional
            Device to move the model to.

        Returns
        -------
        UNet2DDiffuser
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

        obj = cls.__new__(cls)
        nn.Module.__init__(obj)

        obj.num_classes = num_classes
        obj.image_size = image_size
        obj.model_ckpt = model_ckpt
        
        if has_lora:
            base_model = UNet2DModel.from_pretrained(model_ckpt, subfolder="unet")

            base_model.class_embedding = nn.Embedding(
                num_classes,
                base_model.class_embedding.embedding_dim
            )

            model = PeftModel.from_pretrained(base_model, path)

            if not keep_lora:
                model = model.merge_and_unload()
        else:
            model = UNet2DModel.from_pretrained(path)

        obj.model = model
        obj.noise_scheduler = DDPMScheduler.from_pretrained(os.path.join(path, "scheduler"))

        if device is not None:
            obj.to(device)

        return obj
    
    def get_optimizer_scheduler(self):
        initial_lr = 1e-4 # Hyperparameter: Initial learning rate
        optimizer = torch.optim.Adam(self.model.parameters(), lr=initial_lr)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.get_train_parameters()["epochs"])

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
    
    
def train_main():
    accelerator = Accelerator(mixed_precision="no")
    
    model = UNet2DDiffuser()
    train_loader, test_loader = model.get_datasets()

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
            
            noise = torch.randn_like(x)
            timesteps = torch.randint(
                0, model.noise_scheduler.config.num_train_timesteps, (x.shape[0],), dtype=torch.long, device=accelerator.device
            )
            noisy_x = model.noise_scheduler.add_noise(x, noise, timesteps)
            noisy_x = noisy_x.to(accelerator.device, non_blocking=True)

            # Get the model prediction
            pred = model(noisy_x, timesteps, y)  # Note that we pass in the labels y

            pred = pred.sample
            # Calculate the loss
            loss = loss_fn(pred, noise)  # How close is the output to the noise
            
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0) # Gradient clipping
            
            running_loss += loss.item()
            
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        
        lr_scheduler.step()
        accelerator.print(f"[epoch {epoch}] done: loss {running_loss:.4f}")
        accelerator.print(f"[epoch {epoch}] done: lr {lr_scheduler.get_last_lr()[0]:.6f}")
        
        # Save every 1000 epochs
        if (epoch + 1) % 1000 == 0:
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)

                unwrapped.save_model(f"unet_epoch_{epoch+1}-5000epochs.pth")
                
    # Save the model checkpoint
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)

        # Save final model without LoRA adapters
        unwrapped.save_model("unet_epoch_last-5000epochs.pth", save_lora=False)

def generate_main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    ckpt = torch.load("/scr2/vincew/skin-cancer-project/classcond_unet_epoch_3000-5000epochs.pth", map_location="cpu")
    model = UNet2DDiffuser.load_model(ckpt)
    model.to(device)
    model.eval()
    
    class_name = "MEL"  # any of: "MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"
    with torch.no_grad():
        imgs = model.generate_images(
            class_name,   # any of: "MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"
            device,
            batch_size=8
        )
    
    save_image(imgs, f"samples_{class_name}.png", nrow=4)
    print(f"Saved samples to samples_{class_name}.png")