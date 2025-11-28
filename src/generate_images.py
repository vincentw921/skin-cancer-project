import torch
from diffusers import DDPMScheduler
from torchvision.utils import save_image
from models.diffusion import ClassConditionedUnet, HAM10000_LABELS

device = "cuda" if torch.cuda.is_available() else "cpu"

# --- Load model ---
model = ClassConditionedUnet(
    num_classes=7,
)

ckpt = torch.load("/scr2/vincew/skin-cancer-project/classcond_unet_epoch_last-5000epochs.pth", map_location="cpu")
model.load_state_dict(ckpt)
model.to(device)
model.eval()

# --- Create scheduler (match training config!) ---
noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
# choose fewer steps for faster sampling
num_inference_steps = 1000
noise_scheduler.set_timesteps(num_inference_steps, device=device)

def make_label_ids(batch_size, cls_name, device):
    class_id = HAM10000_LABELS.index(cls_name)  # e.g. "mel" -> 4
    labels = torch.full((batch_size,), class_id, dtype=torch.long, device=device)
    return labels

@torch.no_grad()
def sample_images(
    model,
    noise_scheduler,
    class_name: str,
    batch_size: int = 8,
    guidance_scale: float = 3.0,  # 1.0 -> no guidance, >1.0 -> stronger conditioning
):
    device = next(model.parameters()).device
    image_size = model.image_size

    # Start from pure Gaussian noise
    x = torch.randn(batch_size, 3, image_size, image_size, device=device)

    # Conditional labels (hard IDs)
    labels_cond = make_label_ids(batch_size, class_name, device)

    # Unconditional labels = null class id
    labels_uncond = torch.full(
        (batch_size,),
        model.num_classes,           # null_id
        dtype=torch.long,
        device=device,
    )

    for t in noise_scheduler.timesteps:
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

        # Predict noise for cond & uncond
        eps_uncond = model(x, t_batch, labels_uncond, cf_guidance_drop_p=0.0)
        eps_cond   = model(x, t_batch, labels_cond,   cf_guidance_drop_p=0.0)

        # Classifier-free guidance
        eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

        # DDPM update step
        step_out = noise_scheduler.step(eps, t, x)
        x = step_out.prev_sample

    # Map from [-1, 1] (or whatever you used) to [0, 1]
    x = (x.clamp(-1, 1) + 1) / 2.0
    return x

model.eval()
class_name = "vasc"  # any of: "akiec","bcc","bkl","df","mel","nv","vasc"
with torch.no_grad():
    imgs = sample_images(
        model,
        noise_scheduler,
        class_name=class_name,   # any of: "akiec","bcc","bkl","df","mel","nv","vasc"
        batch_size=8,
        guidance_scale=3.0,
    )

# Save as a grid
save_image(imgs, f"samples_{class_name}.png", nrow=4)
print(f"Saved samples to samples_{class_name}.png")