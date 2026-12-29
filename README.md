# edge-poisson-unrolling-deblurring

Official code for

> K. Dinesh Kumar and S. K. Sahoo, **"Edge deployable algorithm unrolling for photon-limited image deblurring,"**
> *Journal of Visual Communication and Image Representation*, Article 105064, 2026 (in press).

The network unrolls ADMM for Poisson deblurring into 8 stages. The data steps (FFT-based x-update and closed-form Poisson update) are exact; a hypernetwork predicts the penalty parameters of every stage from the blur kernel and the photon level; the prior step is a single shared half-split ResUNet denoiser with learned feature splitting, conditioned on the proximal parameter σ_k = 1/√ρ_k. The output is the last denoiser estimate, clipped to [0, 1]. The model has 5.90M parameters.

## Files

| File | Content |
|---|---|
| `models/network_p4ip_Half_Resunet_diff_data_fin_after_conference_sigma.py` | unrolled network (`P4IP_Net`) |
| `models/ResUNet_fin.py` | denoiser (`ResUNet_halfsplit_conv_novel_sigma`) |
| `resnet_basicblock.py` | building blocks of the denoiser |
| `utils/` | FFT convolution, kernel padding, Bayer and registration helpers |
| `demo_syn.py` | synthetic test: blur + Poisson noise on one image, deblur, PSNR/SSIM |
| `demo_real.py` | real low-light measurements (lux5), PSNR/SSIM after registration |

## Installation

```bash
git clone https://github.com/dincodes199/edge-poisson-unrolling-deblurring.git
cd edge-poisson-unrolling-deblurring
pip install -r requirements.txt
```

The results in the paper were obtained with PyTorch 2.3.1. The code runs on GPU or CPU.

## Pretrained model and data

Download from the [Releases](https://github.com/dincodes199/edge-poisson-unrolling-deblurring/releases) page:

- `proposed_poisson_deblur.pth`: the trained model; place it in `checkpoints/`.
- `test_motion_blur_kernels_fin.mat`: the 15 DS15 test motion kernels (9×9, 27×27, 45×45).

Test images: BSDS300. Real data: the photon-limited low-light measurements of Sanghvi et al., "Photon limited non-blind deblurring using algorithm unrolling," IEEE TCI, 2022. Arrange them as

```
data/
├── Images/253027.jpg ...
├── test_motion_blur_kernels_fin.mat
└── real_data/
    ├── lux5/cut0.npy ... cut29.npy, kernel0.npy ... kernel29.npy
    └── lux5_clean/0.png ... 9.png
```

## Usage

**Synthetic.** Zebras (BSDS300 253027), DS15 kernel 5 (27×27), photon level α = 5:

```bash
python demo_syn.py --image data/Images/253027.jpg \
    --kernels data/test_motion_blur_kernels_fin.mat \
    --ckpt checkpoints/proposed_poisson_deblur.pth
```

The final estimate should reach 22.19 dB (observation y/α: 11.50 dB). Other settings: `--kernel_idx 0..14`, `--alpha`, `--seed`.

**Real data.**

```bash
python demo_real.py --data_dir data/real_data --ckpt checkpoints/proposed_poisson_deblur.pth
```

This prints PSNR/SSIM for each measurement and the mean, and saves the reconstructions and `metrics.csv` in `results_real/`. Use `--idxs` to select measurements (e.g. `--idxs 3-29`). The reference is registered to the reconstruction with ORB features and a RANSAC homography, so the scores can vary slightly between runs and OpenCV versions.

## Citation

```bibtex
@article{kumar2026edge,
  author  = {Kumar, Koyyada Dinesh and Sahoo, Sujit Kumar},
  title   = {Edge deployable algorithm unrolling for photon-limited image deblurring},
  journal = {Journal of Visual Communication and Image Representation},
  pages   = {105064},
  year    = {2026}
}
```

## Acknowledgements

The unrolling framework builds on the public code of PhD-Net (Sanghvi et al., IEEE TCI 2022), and the denoiser blocks follow the ResUNet of USRNet (Zhang et al., CVPR 2020).

## Contact

Koyyada Dinesh Kumar, School of Electrical Sciences, Indian Institute of Technology Goa.
