"""
Test FAMCT-Net on a paired dehazing test set and report PSNR / SSIM.

Folder layout expected under --data_dir:
    test/hazy/<name>.png
    test/gt/<name>.png      (same file names)

Evaluation is the one used in the paper:
  - input reflect-padded to a multiple of 32 (needed by the window attention; 512x512 SateHaze1k
    images need no padding, so this is identical to the paper evaluation), output cropped back;
  - PSNR = 10 log10(1 / MSE) on the clamped full-resolution output, averaged over images;
  - SSIM = pytorch_msssim on both images average-pooled to (H4/d, W4/d), with H4 = ((H + 4) // 4) * 4
    and d = round(min(H4, W4) / 256); for 512x512 images this is 258x258, as in the paper.

Example:
    python test.py --data_dir ./SateHaze1k/thin --weights checkpoints/famct_thin.pkl --save_dir results/thin
"""
import os
import argparse
import time

import torch
import torch.nn.functional as f
from torchvision.transforms import functional as F
from PIL import Image
from pytorch_msssim import ssim

from models.famct_net import build_net

FACTOR = 32          # the window attention at 1/4 scale needs sizes divisible by 32 (512x512 images need no padding)
EXT = ('.png', '.jpg', '.jpeg')


def load_model(weights, device):
    model = build_net()
    state = torch.load(weights, map_location='cpu')
    model.load_state_dict(state['model'] if isinstance(state, dict) and 'model' in state else state, strict=True)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True, help='folder containing test/hazy and test/gt')
    ap.add_argument('--weights', required=True, help='checkpoint (.pkl)')
    ap.add_argument('--save_dir', default='', help='if set, dehazed images are written here')
    ap.add_argument('--cpu', action='store_true', help='run on CPU')
    args = ap.parse_args()

    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    model = load_model(args.weights, device)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    hazy_dir = os.path.join(args.data_dir, 'test', 'hazy')
    gt_dir = os.path.join(args.data_dir, 'test', 'gt')
    names = sorted(n for n in os.listdir(hazy_dir) if n.lower().endswith(EXT))

    psnrs, ssims, times = [], [], []
    with torch.no_grad():
        for i, name in enumerate(names):
            x = F.to_tensor(Image.open(os.path.join(hazy_dir, name)).convert('RGB'))[None].to(device)
            y = F.to_tensor(Image.open(os.path.join(gt_dir, name)).convert('RGB'))[None].to(device)

            h, w = x.shape[2], x.shape[3]
            H, W = ((h + FACTOR) // FACTOR) * FACTOR, ((w + FACTOR) // FACTOR) * FACTOR
            padh = H - h if h % FACTOR != 0 else 0
            padw = W - w if w % FACTOR != 0 else 0
            x = f.pad(x, (0, padw, 0, padh), 'reflect')

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
            pred = model(x)[2][:, :, :h, :w]
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append(time.time() - t0)

            pred = torch.clamp(pred, 0, 1)
            p = (10 * torch.log10(1 / f.mse_loss(pred, y))).item()
            # SSIM pooling size exactly as in the paper evaluation: H4 = ((h + 4) // 4) * 4
            # (516 for a 512 image), d = round(min(H4, W4) / 256), pooled to (H4 / d, W4 / d)
            H4, W4 = ((h + 4) // 4) * 4, ((w + 4) // 4) * 4
            d = max(1, round(min(H4, W4) / 256))
            s = ssim(f.adaptive_avg_pool2d(pred, (int(H4 / d), int(W4 / d))),
                     f.adaptive_avg_pool2d(y, (int(H4 / d), int(W4 / d))),
                     data_range=1, size_average=False).item()
            psnrs.append(p)
            ssims.append(s)
            print('%3d %-20s PSNR %.2f  SSIM %.4f' % (i + 1, name, p, s))

            if args.save_dir:
                F.to_pil_image((pred + 0.5 / 255).clamp(0, 1).squeeze(0).cpu(), 'RGB').save(
                    os.path.join(args.save_dir, name))

    print('=' * 50)
    print('Images: %d' % len(names))
    print('Average PSNR: %.2f dB' % (sum(psnrs) / len(psnrs)))
    print('Average SSIM: %.4f' % (sum(ssims) / len(ssims)))
    print('Average time: %.4f s / image' % (sum(times[1:]) / max(1, len(times) - 1)))


if __name__ == '__main__':
    main()
