"""Real-data test on the photon-limited low-light measurements (lux5) of Sanghvi et al.

Each Bayer measurement is split into its four colour planes, each plane is deblurred by the network
with the photon level estimated from the data, the planes are recombined, and the result is
registered (ORB + RANSAC homography) and white-balanced to the clean reference before PSNR/SSIM.
This is the evaluation pipeline used for the real-data results in the paper.

Expected folder layout of --data_dir:
    lux5/cut<i>.npy, lux5/kernel<i>.npy       i = 0..29  (noisy measurement, blur kernel)
    lux5_clean/<i//3>.png                      clean reference

Example:
    python demo_real.py --data_dir data/real_data --ckpt checkpoints/proposed_poisson_deblur.pth
"""
import argparse
import inspect
import csv
import os
import numpy as np
import cv2
import torch
from skimage.metrics import structural_similarity as ssim

from models.network_p4ip_Half_Resunet_diff_data_fin_after_conference_sigma import P4IP_Net
from utils.utils_test import rggb_to_rgb, p4ip_wrapper_pad, img_register, gray_world_whitebalance, change_whitebalance
from utils.utils_deblur import pad


def parse_idxs(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def deblur_measurement(p4ip, data_dir, IDX):
    y = np.load(os.path.join(data_dir, "lux5", "cut%d.npy" % IDX))        # noisy measurement
    k = np.load(os.path.join(data_dir, "lux5", "kernel%d.npy" % IDX))     # blur kernel
    y = np.clip(y.astype(np.float32), 0, np.inf); k = np.clip(k.astype(np.float32), 0, np.inf)
    k /= np.sum(np.ravel(k))
    k = pad(k, [65, 65])
    MODE = 'RGGB' if IDX in [15, 20, 24] else 'BGGR'

    y_list = [y[0::2, 0::2], y[0::2, 1::2], y[1::2, 0::2], y[1::2, 1::2]]
    H, W = np.shape(y)
    M_list = [np.mean(np.ravel(yc)) / 0.33 for yc in y_list]               # photon level per plane

    with torch.no_grad():
        rggb = []
        for yc, M in zip(y_list, M_list):
            x_rec = p4ip_wrapper_pad(yc, k, M, p4ip)
            rggb.append(x_rec * M)

    MODE = 'BGGR' if IDX in [15, 20, 24] else 'RGGB'
    x_p4ip = rggb_to_rgb(rggb, H, W, MODE); x_p4ip = gray_world_whitebalance(x_p4ip) / 2.0
    y_rgb = rggb_to_rgb(y_list, H, W, MODE); y_rgb = gray_world_whitebalance(y_rgb) / 2.0
    return x_p4ip, y_rgb


def evaluate(x_p4ip, data_dir, IDX):
    x_gt = cv2.imread(os.path.join(data_dir, "lux5_clean", "%d.png" % int(IDX / 3)))
    x_gt = np.flip(x_gt, 2)                                                 # BGR -> RGB
    # register the reference to the reconstruction, then match the white balance
    x_norm = (x_p4ip - np.min(x_p4ip)) / (np.max(x_p4ip) - np.min(x_p4ip))
    im_register, _ = img_register(x_gt, (x_norm * 255).astype(np.uint8))
    im_estimated, im_register = change_whitebalance(x_p4ip, im_register.astype(np.float32))
    err = im_register - im_estimated
    psnr = -20 * np.log10(np.sqrt(np.mean(err ** 2)) / 255.0)
    if 'channel_axis' in inspect.signature(ssim).parameters:   # scikit-image >= 0.19
        ssim_val = ssim(im_register, im_estimated, channel_axis=2, data_range=255)
    else:                                                       # older scikit-image, same computation
        ssim_val = ssim(im_register, im_estimated, multichannel=True, data_range=255)
    return psnr, ssim_val, im_estimated


def main():
    ap = argparse.ArgumentParser(description="Real-data test (lux5)")
    ap.add_argument("--data_dir", required=True, help="folder containing lux5/ and lux5_clean/")
    ap.add_argument("--ckpt", default="checkpoints/proposed_poisson_deblur.pth")
    ap.add_argument("--idxs", default="0-29", help="measurement indices, e.g. 0-29 or 3,7,12")
    ap.add_argument("--save_dir", default="results_real")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p4ip = P4IP_Net()
    p4ip.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=True)
    p4ip.to(dev).eval()

    os.makedirs(args.save_dir, exist_ok=True)
    rows = []
    for IDX in parse_idxs(args.idxs):
        x_p4ip, _ = deblur_measurement(p4ip, args.data_dir, IDX)
        psnr, ssim_val, im_est = evaluate(x_p4ip, args.data_dir, IDX)
        cv2.imwrite(os.path.join(args.save_dir, "estimated_%d.png" % IDX),
                    np.flip(np.clip(im_est, 0, 255).astype(np.uint8), 2))
        rows.append([IDX, psnr, ssim_val])
        print(f"measurement {IDX:2d}: PSNR {psnr:6.2f} dB   SSIM {ssim_val:.4f}")

    mean_psnr = np.mean([r[1] for r in rows]); mean_ssim = np.mean([r[2] for r in rows])
    print(f"mean over {len(rows)} measurements: PSNR {mean_psnr:.2f} dB   SSIM {mean_ssim:.4f}")
    with open(os.path.join(args.save_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["idx", "psnr", "ssim"]); w.writerows(rows)
        w.writerow(["mean", mean_psnr, mean_ssim])


if __name__ == "__main__":
    main()
