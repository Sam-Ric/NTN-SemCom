#   autoencoder.py
#
#   Python side of the semantic-communication scenario. It is a service the
#   ns-3 simulation calls through the ns3-ai bridge:
#
#     OP_ENCODE  item                      -> quantized latent bytes
#     OP_DECODE  item, bytes, rx mask      -> PSNR / SSIM of the reconstruction
#
#   The network (packet loss, delay, deadline) lives entirely in C++. Python
#   only sees which fragments arrived.
#

from time import strftime
import sys
import traceback
from pathlib import Path
import numpy as np
from datetime import datetime

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODEL_NAME = "stabilityai/sd-vae-ft-mse"
IMG_SIZE = 256                                      # must be a multiple of 8
LAT_SHAPE = (1, 4, IMG_SIZE // 8, IMG_SIZE // 8)    # SD VAE: 4 latent channels
LAT_BYTES = int(np.prod(LAT_SHAPE))                 # 1 byte per latent value after quantization
Q_RANGE = 4.0                                       # latent clipped to [-Q_RANGE, +Q_RANGE]; calibrate on your data

HERE = Path(__file__).resolve().parent
SAMPLES_DIR = HERE / "samples"
OUT_DIR = HERE / "outputs"


# ---------------------------------------------------------------------------
# Pure numpy helpers: quantization and erasure handling
# ---------------------------------------------------------------------------
def quantize(z: np.ndarray, q_range: float = Q_RANGE) -> bytes:
    """float latent -> uint8 bytes. 128 encodes exactly 0.0."""
    q = np.round(np.clip(z, -q_range, q_range) / q_range * 127.0) + 128.0
    return q.astype(np.uint8).tobytes()


def dequantize(buf: np.ndarray, q_range: float = Q_RANGE) -> np.ndarray:
    """uint8 bytes -> float latent."""
    return (buf.astype(np.float32) - 128.0) / 127.0 * q_range


def apply_erasures(buf: np.ndarray, mask: int, n_frags: int, frag_bytes: int) -> np.ndarray:
    """Overwrite the bytes of every fragment that did not arrive with 128 (= latent 0.0).

    The C++ buffer is zero-filled where fragments are missing, and byte 0 would
    dequantize to -q_range, so the erased regions must be reset explicitly.
    """
    out = buf.copy()
    for i in range(n_frags):
        if not (mask >> i) & 1:
            out[i * frag_bytes:(i + 1) * frag_bytes] = 128
    return out


# ---------------------------------------------------------------------------
# Model-dependent code
# ---------------------------------------------------------------------------
class SemanticCodec:
    def __init__(self, bridge):
        import torch
        from diffusers import AutoencoderKL
        from PIL import Image

        self.B = bridge
        self.torch = torch
        self.Image = Image
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vae = AutoencoderKL.from_pretrained(MODEL_NAME).to(self.device).eval()
        self.scale = self.vae.config.scaling_factor

        self.paths = sorted(
            p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if not self.paths:
            raise FileNotFoundError(f"no images found in {SAMPLES_DIR}")
        OUT_DIR.mkdir(exist_ok=True)
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        self.run_dir = OUT_DIR / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.store = {}

    # -- helpers ---------------------------------------------------------
    def _load(self, item: int):
        img = self.Image.open(self.paths[item % len(self.paths)]).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), self.Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0   # HxWx3 in [0,1]

    def _t(self, arr: np.ndarray):
        return self.torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    def _to_tensor(self, img01: np.ndarray):
        t = self._t(img01 * 2.0 - 1.0)   # [-1, 1]
        return t.permute(2, 0, 1).unsqueeze(0).to(self.device)

    # -- OP_ENCODE ---------------------------------------------------------
    def encode(self, item: int) -> bytes:
        img01 = self._load(item)
        self.store[item] = img01
        with self.torch.inference_mode():
            z = self.vae.encode(self._to_tensor(img01)).latent_dist.mode() * self.scale
        payload = quantize(z.float().cpu().numpy())
        assert len(payload) == LAT_BYTES
        return payload

    # -- OP_DECODE ---------------------------------------------------------
    def decode(self, item: int, payload: bytes, mask: int, n_frags: int):
        orig = self.store.pop(item)
        received = bin(mask).count("1")

        # Nothing arrived: there is nothing to decode. Convention: worst-case metrics.
        if mask == 0:
            self._save(orig, None, item, received, n_frags, None)
            return 1.0, 0.0, 0.0

        buf = np.frombuffer(payload, dtype=np.uint8)
        if buf.size != LAT_BYTES:
            raise ValueError(f"payload is {buf.size} bytes, expected {LAT_BYTES}")
        buf = apply_erasures(buf, mask, n_frags, self.B.FRAG_BYTES)
        z = dequantize(buf).reshape(LAT_SHAPE)

        with self.torch.inference_mode():
            zt = self._t(z).to(self.device)
            recon = self.vae.decode(zt / self.scale).sample
        recon01 = ((recon.squeeze(0).permute(1, 2, 0) + 1.0) * 0.5).clamp(0.0, 1.0)
        recon01 = recon01.float().cpu().numpy()

        mse = float(np.mean((recon01 - orig) ** 2))
        psnr = 99.0 if mse <= 1e-10 else float(10.0 * np.log10(1.0 / mse))
        from skimage.metrics import structural_similarity
        ssim = float(structural_similarity(orig, recon01, channel_axis=2, data_range=1.0))

        self._save(orig, recon01, item, received, n_frags, psnr)
        return mse, psnr, ssim

    # -- output image --------------------------------------------------------
    def _save(self, orig, recon01, item, received, n_frags, psnr):
        from PIL import ImageDraw
        Image = self.Image
        header_h = 28
        canvas = Image.new("RGB", (IMG_SIZE * 2, IMG_SIZE + header_h), (20, 20, 20))
        canvas.paste(Image.fromarray((orig * 255).astype(np.uint8)), (0, header_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), f"UE1 original (item {item})", fill=(240, 240, 240))
        if recon01 is None:
            panel = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (35, 15, 15))
            ImageDraw.Draw(panel).text((16, IMG_SIZE // 2 - 8), "NOTHING RECEIVED", fill=(255, 110, 110))
            canvas.paste(panel, (IMG_SIZE, header_h))
            draw.text((IMG_SIZE + 8, 8), f"UE2 ({received}/{n_frags} fragments)", fill=(255, 140, 140))
        else:
            canvas.paste(Image.fromarray((recon01 * 255).astype(np.uint8)), (IMG_SIZE, header_h))
            draw.text((IMG_SIZE + 8, 8),
                      f"UE2 ({received}/{n_frags} fragments, {psnr:.1f} dB)", fill=(240, 240, 240))
        canvas.save(self.run_dir / f"compare_item_{item:04d}.png")


# ---------------------------------------------------------------------------
# Main loop: serve requests from the simulation
# ---------------------------------------------------------------------------
def main():
    import semcom_bridge as B   # pyrefly: ignore
    from ns3ai_utils import Experiment

    # Forward --key=value arguments to the ns-3 executable
    ns3_setting = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)

    codec = SemanticCodec(B)                 # load the model BEFORE starting ns-3
    ns3_setting.setdefault("csv", str(codec.run_dir / "semcom_results.csv"))
    print(f"[semcom] Run outputs durectory: {codec.run_dir}")

    exp = Experiment("ntn-semcom", "../..", B, handleFinish=True)
    msg = exp.run(setting=ns3_setting or None, show_output=True)

    try:
        while True:
            # 1) receive a request
            msg.PyRecvBegin()
            if msg.PyGetFinished():
                break
            e = msg.GetCpp2PyStruct()
            op, item, mask, n_frags = e.op, e.item, e.rxMask, e.nFrags
            payload = e.get_payload() if op == B.OP_DECODE else b""
            msg.PyRecvEnd()                  # fields are copied out: C++ may now reuse the memory

            # 2) compute. An error must not break the handshake: report it via `status`.
            status, out_bytes, mse, psnr, ssim = 0, b"", 0.0, 0.0, 0.0
            try:
                if op == B.OP_ENCODE:
                    out_bytes = codec.encode(item)
                elif op == B.OP_DECODE:
                    mse, psnr, ssim = codec.decode(item, payload, mask, n_frags)
                else:
                    raise ValueError(f"unknown op {op}")
            except Exception:
                traceback.print_exc()
                status = 1

            # 3) reply
            msg.PySendBegin()
            a = msg.GetPy2CppStruct()
            a.status = status
            a.mse, a.psnr, a.ssim = mse, psnr, ssim
            if out_bytes:
                a.set_payload(out_bytes)
            else:
                a.len = 0
            msg.PySendEnd()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    finally:
        print("Finally exiting...")
        del exp


if __name__ == "__main__":
    main()