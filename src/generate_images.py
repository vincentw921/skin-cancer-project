import torch
import torch.nn as nn
from diffusers import DDPMScheduler, UNet2DModel
from torchvision.utils import save_image

from datasets.dataset import class_names

device = "cuda" if torch.cuda.is_available() else "cpu"
num_classes = 8 # including 'unknown' class

def make_label_ids(batch_size, cls_name, device):
    class_id = class_names.index(cls_name)
    labels = torch.full((batch_size,), class_id, dtype=torch.long, device=device)
    return labels

@torch.no_grad()
def sample_latent_images_with_token_embeddings(
    model,
    class_embed,
    noise_scheduler,
    class_name: str,
    batch_size: int = 8,
    scale: float = 3.0
):
    def class_encoder_hidden_states(class_ids: torch.LongTensor):
        # class_ids: [B]
        x = class_embed(class_ids)        # [B, D]
        x = x.unsqueeze(1)               # [B, 1, D]
        return x
    device = next(model.parameters()).device

    # Start from pure Gaussian noise (MATCH UNET INPUT CHANNELS)
    x = torch.randn(batch_size, model.config.in_channels, model.sample_size, model.sample_size, device=device)

    labels_cond = make_label_ids(batch_size, class_name, device)
    encoder_hidden_states = class_encoder_hidden_states(labels_cond).to(x.dtype)  # [B,K,D] in fp16
    cfg_states = torch.full((batch_size,), num_classes - 1, device=device, dtype=torch.long)
    cfg_states = class_encoder_hidden_states(cfg_states).to(x.dtype)  # [B,K,D] in fp16

    for t in noise_scheduler.timesteps:
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

        eps_cond = model(x, t_batch, encoder_hidden_states=encoder_hidden_states).sample
        eps_uncond = model(x, t_batch, encoder_hidden_states=cfg_states).sample  # 'unknown' class
        eps = eps_uncond + scale * (eps_cond - eps_uncond)
        
        step_out = noise_scheduler.step(eps, t, x)
        x = step_out.prev_sample

    return x

@torch.no_grad()
def sample_latent_images(
    model,
    noise_scheduler,
    class_name: str,
    batch_size: int = 8,
    scale: float = 3.0,
):
    device = next(model.parameters()).device

    # Handle PEFT-wrapped models (PeftModel) and plain diffusers models
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = getattr(base, "config", None)

    # Pull shape info from config when available
    in_channels = cfg.in_channels if cfg is not None and hasattr(cfg, "in_channels") else 3
    sample_size  = cfg.sample_size  if cfg is not None and hasattr(cfg, "sample_size")  else base.sample_size

    # Start from pure Gaussian noise (MATCH UNET INPUT CHANNELS)
    x = torch.randn(batch_size, in_channels, sample_size, sample_size, device=device)

    labels_cond = make_label_ids(batch_size, class_name, device)

    # Pre-build unconditional labels once (saves work)
    labels_uncond = torch.full(
        (batch_size,),
        num_classes - 1,  # your "unknown" class
        device=device,
        dtype=torch.long,
    )

    for t in noise_scheduler.timesteps:
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

        eps_cond = model(x, t_batch, labels_cond).sample
        eps_uncond = model(x, t_batch, labels_uncond).sample
        eps = eps_uncond + scale * (eps_cond - eps_uncond)
        
        # noise_scheduler.add_noise(latents, noise, timesteps)

        step_out = noise_scheduler.step(eps, t, x)
        x = step_out.prev_sample

    # If you're sampling LATENTS (4ch), DO NOT pretend these are RGB images.
    # Return raw latents; decode with a VAE outside this function.
    return x

def main():
    # --- Load model ---
    # model = UNet2DModel(
    #             sample_size=64,
    #             in_channels=3,   # concat class embedding planes
    #             out_channels=3,                   # predict noise for RGB
    #             layers_per_block=2,
    #             block_out_channels=(224, 448, 672, 896),
    #             num_class_embeds=num_classes
    #         )

    # ckpt = torch.load("/scr2/vincew/skin-cancer-project/classcond_unet_epoch_last-5000epochs.pth", map_location="cpu")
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

    model = get_peft_model(model, unet_lora_config)

    ckpt = torch.load("/scr2/vincew/skin-cancer-project/classcond_unet_epoch_3000-5000epochs.pth", map_location="cpu")
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    # --- Create scheduler (match training config!) ---
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    # choose fewer steps for faster sampling
    num_inference_steps = 1000
    noise_scheduler.set_timesteps(num_inference_steps, device=device)
    
    # --- Generate samples ---
    model.eval()
    class_name = "MEL"  # any of: "MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"
    with torch.no_grad():
        imgs = sample_images(
            model,
            noise_scheduler,
            class_name=class_name,   # any of: "MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"
            batch_size=8
        )

    # Save as a grid
    save_image(imgs, f"samples_{class_name}.png", nrow=4)
    print(f"Saved samples to samples_{class_name}.png")
    
if __name__ == "__main__":
    main()