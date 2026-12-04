# Model Weights

Place a compatible automatic-picking checkpoint here as `unet1.pth`, or select
a `.pth`/`.pt` file from the picking window.

Download the pre-trained `unet1.pth` (~151 MB) directly from:
- GitHub Release `v1.0.0`: <https://github.com/shr1998/DISpy-public/releases/tag/v1.0.0>
- Mendeley Data (`models/unet1.pth`): <https://doi.org/10.17632/6stx9wytt9.2>

The checkpoint must be a PyTorch `state_dict` compatible with `UNet(6)` from
[`dispy/unet.py`](../dispy/unet.py) (SHA-256: `DEFC4349BF5374331CAB3ECC069DFE2CD1617B61FBC85290EB35A93B4A787EBE`). Model binaries are excluded from Git because `unet1.pth` exceeds GitHub's 100 MB normal file limit.
