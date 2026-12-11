# LaneLoom

LaneLoom detects 3D lanes from front-view camera images and LiDAR.

## OpenLane Demo

[![LaneLoom lane predictions in the front camera, bird's-eye view, and 3D view](https://raw.githubusercontent.com/zychen0x0/LaneLoom/626971f83f4893bc81bc84e90eaaac67aca831f7/docs/media/openlane-demo.webp)](https://raw.githubusercontent.com/zychen0x0/LaneLoom/626971f83f4893bc81bc84e90eaaac67aca831f7/docs/media/openlane-demo.mp4)

[Download the full demo (MP4, 19.8 s)](https://raw.githubusercontent.com/zychen0x0/LaneLoom/626971f83f4893bc81bc84e90eaaac67aca831f7/docs/media/openlane-demo.mp4)

![LaneLoom 6-second looping preview of the OpenLane grade change scene](https://github.com/user-attachments/assets/02e4671a-03e0-4190-be55-9541d51449ee)

[Download the full demo (1080p MP4, 19.8 s)](https://github.com/zychen0x0/LaneLoom/releases/download/openlane-demo/segment-7650923902987369309_epoch86_github.mp4)

![LaneLoom 6-second looping preview of OpenLane segment 6491418762940479413](https://github.com/user-attachments/assets/0162eb78-fa3a-4d9e-a14d-48bde4af2fe4)

[Download the full demo (1080p MP4, 19.8 s)](https://github.com/zychen0x0/LaneLoom/releases/download/openlane-demo/segment-6491418762940479413_epoch86_github.mp4)

![LaneLoom 6-second looping preview of OpenLane segment 13415985003725220451](https://github.com/user-attachments/assets/eaf24625-e4fe-4e0e-b699-e859ccd77ac4)

[Download the full demo (1080p MP4, 19.8 s)](https://github.com/zychen0x0/LaneLoom/releases/download/openlane-demo/segment-13415985003725220451_epoch86_github.mp4)

![LaneLoom 6-second looping preview of OpenLane segment 7799643635310185714](https://github.com/user-attachments/assets/a8b8ec1b-8b21-43e0-9c6b-53e16c0254dc)

[Download the full demo (1080p MP4, 19.8 s)](https://github.com/zychen0x0/LaneLoom/releases/download/openlane-demo/segment-7799643635310185714_epoch86_github.mp4)

![LaneLoom 6-second looping preview of OpenLane segment 17763730878219536361](https://github.com/user-attachments/assets/26cd6746-8036-4bd3-975f-3dede5a1acd7)

[Download the full demo (1080p MP4, 19.8 s)](https://github.com/zychen0x0/LaneLoom/releases/download/openlane-demo/segment-17763730878219536361_epoch86_github.mp4)

## Setup

Set up the environment and prepare the OpenLane data before running the commands from the repository root. [Installation](docs/installation.md) · [Data preparation](docs/data_preparation.md)

## OpenLane Training

Train the multiframe model on two GPUs.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 tools/train.py \
  configs/main/laneloom_openlane_image_lidar_temporal.py --launcher pytorch
```

## OpenLane Evaluation

Evaluate a checkpoint on the official validation split using its training configuration.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/test.py \
  configs/main/laneloom_openlane_image_lidar_temporal.py \
  /path/to/checkpoint.pth --case validation
```

For single-frame runs, use `configs/main/laneloom_openlane_image_lidar.py` in both commands. [Training and evaluation guide](docs/train_eval.md)

## Data License and Citation

OpenLane uses the Waymo Open Dataset and is distributed under CC BY-NC-SA 4.0 and the Waymo Dataset License Agreement for Non-Commercial Use. Cite PersFormer when referencing OpenLane. [OpenLane license](https://github.com/OpenDriveLab/OpenLane#license) · [Waymo dataset terms](https://waymo.com/open/terms/) · [BibTeX citation](https://github.com/OpenDriveLab/OpenLane#citation)
