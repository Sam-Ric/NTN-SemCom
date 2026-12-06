#   autoencoder.py
#
#   Handles the Semantic Communication encoding and decoding logic,
#   using PyTorch and Hugging Face tools and pre-trained autoencoders.


import semcom_bridge as py_binding  # pyrefly: ignore
from ns3ai_utils import Experiment
import sys
import traceback
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from diffusers import AutoencoderKL

# Model setup
LATENT_DIM = 32
MODEL_NAME = "stabilityai/sd-vae-ft-mse"
IMG_SIZE = 256  # multiple of 8 latent map

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vae = AutoencoderKL.from_pretrained(MODEL_NAME).to(device).eval()

# Reconstruction setup
out_dir = Path(__file__).resolve().parent / "outputs"
out_dir.mkdir(exist_ok=True)

def save_comparison(
    orig_img: Image.Image,
    recon_img: Image.Image,
    step: int,
    snr_db: float,
):
    orig_resized = orig_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    recon_resized = recon_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (IMG_SIZE * 2, IMG_SIZE + 24), (20, 20, 20))
    canvas.paste(orig_resized, (0, 24))
    canvas.paste(recon_resized, (IMG_SIZE, 24))

    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), "UE1 Original", fill=(240, 240, 240))
    draw.text((IMG_SIZE + 8, 4), f"UE2 RX (step={step}, SNR={snr_db:.1f} dB)", fill=(240, 240, 240))
    canvas.save(out_dir / f"compare_step_{step:02d}.png")

# Sample semantic message
sample_img = Image.open(Path(__file__).resolve().parent / "samples" / "test.jpg").convert("RGB")
vae_input_img = sample_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)

img_tensor = (
    torch.from_numpy(np.asarray(vae_input_img, dtype=np.float32) / 127.5 - 1.0)
    .permute(2, 0, 1)
    .unsqueeze(0)
    .to(device)
)

def save_lost_packet(orig_img: Image.Image, step: int, snr_db: float):
    header_h = 32
    orig_resized = orig_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    lost_panel = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (35, 15, 15))
    draw_lost = ImageDraw.Draw(lost_panel)
    draw_lost.text((16, IMG_SIZE // 2 - 8), "PACKET LOST", fill=(255, 110, 110))

    canvas = Image.new("RGB", (IMG_SIZE * 2, IMG_SIZE + header_h), (20, 20, 20))
    canvas.paste(orig_resized, (0, header_h))
    canvas.paste(lost_panel, (IMG_SIZE, header_h))

    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), "UE1 Original", fill=(240, 240, 240))
    draw.text(
        (IMG_SIZE + 10, 8),
        f"UE2 RX (step={step}, SNR={snr_db:.1f} dB, LOST)",
        fill=(255, 140, 140),
    )
    canvas.save(out_dir / f"compare_step_{step:02d}.png")

with torch.no_grad():
    clean_latents = vae.encode(img_tensor).latent_dist.mode() * vae.config.scaling_factor


def transmit_semantic_vae(latents: torch.Tensor, snr_db: float, sat_index: int):
    if sat_index < 0:
        return [0.0] * LATENT_DIM, None, 1.0, 0

    with torch.no_grad():
        sig_power = torch.mean(latents ** 2).clamp(min=1e-8)
        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_std = torch.sqrt(sig_power / snr_linear)
        noisy_latents = latents + torch.randn_like(latents) * noise_std

        # Decode noisy VAE latents back to image space
        recon = vae.decode(noisy_latents / vae.config.scaling_factor).sample
        recon_loss = float(torch.mean((recon - img_tensor) ** 2).item())

    recon_01 = ((recon.squeeze(0).permute(1, 2, 0) + 1.0) * 0.5).clamp(0.0, 1.0)
    recon_img = Image.fromarray((recon_01.cpu().numpy() * 255.0).astype(np.uint8), mode="RGB")

    # Send first LATENT_DIM floats across the fixed 32-element shared-memory array
    latent_summary = noisy_latents.flatten()[:LATENT_DIM].detach().cpu().tolist()
    return latent_summary, recon_img, recon_loss, 1

# Running the experiment
exp = Experiment("ntn-semcom", "../..", py_binding, handleFinish=True)
msgInterface = exp.run(show_output=True)

try:
    while True:
        # Receive from C++ side
        msgInterface.PyRecvBegin()
        if msgInterface.PyGetFinished():
            break
        env = msgInterface.GetCpp2PyStruct()
        msgInterface.PyRecvEnd()

        # Transform data
        out_latent, recon_img, recon_loss, valid = transmit_semantic_vae(
            clean_latents, env.snr_db, env.sat_index
        )
        if valid == 1 and recon_img is not None:
            save_comparison(sample_img, recon_img, env.step, env.snr_db)
        else:
            save_lost_packet(sample_img, env.step, env.snr_db)

        # Send to C++ side
        msgInterface.PySendBegin()
        act = msgInterface.GetPy2CppStruct()
        act.set_latent(out_latent)
        act.recon_loss = recon_loss
        act.valid = valid
        msgInterface.PySendEnd()
except Exception as e:
    exc_type, exc_value, exc_traceback = sys.exc_info()
    print("Exception occurred: {}".format(e))
    print("Traceback:")
    traceback.print_tb(exc_traceback)
    exit(1)
finally:
    print("Finally exiting...")
    del exp