"""Synthetic test: blur one image, add Poisson noise at photon level alpha, deblur, report PSNR/SSIM.

Default setting reproduces the example of the paper's seminar run:
BSDS300 image 253027 (zebras) as 256x256 grey, DS15 motion kernel index 5 (27x27), alpha = 5,
noise seed 101*kernel_idx + alpha  ->  final estimate 22.19 dB with the released model.

Example:
    python demo_syn.py --image data/Images/253027.jpg \
        --kernels data/test_motion_blur_kernels_fin.mat --ckpt checkpoints/proposed_poisson_deblur.pth
"""
import argparse
import os
import numpy as np
from numpy.fft import fft2, ifft2
from PIL import Image
from scipy.io import loadmat
from skimage.metrics import structural_similarity
import torch

from models.network_p4ip_Half_Resunet_diff_data_fin_after_conference_sigma import P4IP_Net
from utils.utils_deblur import psf2otf
from utils.utils_torch import img_to_tens, scalar_to_tens


def psnr(x, x_hat):
    """PSNR on [0, 1] images, as used in the paper: -20 log10(||x_hat - x|| / sqrt(N))."""
    return -20 * np.log10(np.linalg.norm(x_hat - x) / np.sqrt(x.size))


def load_image(path, size=256):
    x = np.asarray(Image.open(path)) / 255.0
    if x.ndim > 2:
        x = np.mean(x, axis=2)
    return np.asarray(Image.fromarray(x).resize((size, size)))


def main():
    ap = argparse.ArgumentParser(description="Synthetic photon-limited deblurring test")
    ap.add_argument("--image", required=True, help="clean test image (e.g. BSDS300 253027.jpg)")
    ap.add_argument("--kernels", required=True, help="test_motion_blur_kernels_fin.mat (DS15)")
    ap.add_argument("--kernel_idx", type=int, default=5, help="0-4: 9x9, 5-9: 27x27, 10-14: 45x45")
    ap.add_argument("--alpha", type=float, default=5.0, help="photon level")
    ap.add_argument("--seed", type=int, default=None, help="default: 101*kernel_idx + int(alpha)")
    ap.add_argument("--ckpt", default="checkpoints/proposed_poisson_deblur.pth")
    ap.add_argument("--save_dir", default="results_syn")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = P4IP_Net()
    net.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=True)
    net = net.to(dev).eval()

    x = load_image(args.image)
    H, W = x.shape
    ks = loadmat(args.kernels, squeeze_me=True)["allTestKernels"].flatten()
    k = np.clip(np.array(ks[args.kernel_idx], np.float64), 0, None)
    k = k / k.sum()

    seed = args.seed if args.seed is not None else 101 * args.kernel_idx + int(args.alpha)
    rng = np.random.default_rng(seed)
    _, k_fft = psf2otf(k, [H, W])
    y = rng.poisson(np.maximum(args.alpha * np.real(ifft2(fft2(x) * k_fft)), 0)).astype(np.float32)

    with torch.no_grad():
        z_list = net(img_to_tens(y).to(dev).float(), img_to_tens(k).to(dev).float(),
                     scalar_to_tens(args.alpha).to(dev))
    x_hat = np.clip(z_list[-1].cpu().numpy()[0, 0], 0, 1)    # output = last stage, clipped to [0, 1]
    y_disp = np.clip(y / args.alpha, 0, 1)

    print(f"observation y/alpha : PSNR {psnr(x, y_disp):6.2f} dB   SSIM {structural_similarity(x, y_disp, data_range=1.0):.3f}")
    print(f"proposed            : PSNR {psnr(x, x_hat):6.2f} dB   SSIM {structural_similarity(x, x_hat, data_range=1.0):.3f}")

    os.makedirs(args.save_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.image))[0]
    tag = f"{name}_k{args.kernel_idx}_a{args.alpha:g}"
    Image.fromarray((y_disp * 255).round().astype(np.uint8)).save(os.path.join(args.save_dir, tag + "_observed.png"))
    Image.fromarray((x_hat * 255).round().astype(np.uint8)).save(os.path.join(args.save_dir, tag + "_proposed.png"))
    print("saved to", args.save_dir)


if __name__ == "__main__":
    main()
