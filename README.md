# Large Self-Supervised Models Bridge the Gap in Domain Adaptive Object Detection

This is the PyTorch implementation of our CVPR 2025 paper: <br>
**Large Self-Supervised Models Bridge the Gap in Domain Adaptive Object Detection**<br>
 Marc-Antoine Lavoie, Anas Mahmoud, Steven Waslander<br>
IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025 <br>
[[Paper](https://arxiv.org/pdf/2503.23220)]

`DINO Teacher` is a domain adaptive object detection method that leverages VFMs as a source of pseudo-labels and for cross-domain alignment. Our work is based off [`Adaptive Teacher`](https://github.com/facebookresearch/adaptive_teacher).

<p align="center">
<img src="schematic.png" width="85%">
</p>

## Installation
Please refer to [INSTALL.md](INSTALL.md) for the installation of `DINO Teacher`.

## Training
- Train the DINO labeller (you can replace the test datasets).
```shell
python train_net.py\
      --num-gpus 2\
      --config configs/vit_labeller.yaml\
      OUTPUT_DIR output/dino_label/test_vitl\
      SOLVER.IMG_PER_BATCH_LABEL 8\
      DATASETS.TEST '("cityscapes_val","cityscapes_foggy_val","BDD_day_val")'\
      SEMISUPNET.DINO_BBONE_MODEL dinov2_vitl14
```

- Generate the target domain pseudo-labels. Note that we evaluate on the train split (`DATASETS.TEST=("BDD_day_train",)`) to generate the train split pseudo-labels. We use the checkpoint resuming function, and so you should set the desired model by specifying the `OUTPUT_DIR` config variable and setting the desired checkpoint in the `last_checkpoint` file. The `SEMISUPNET.DINO_BBONE_MODEL` parameter initializes the ViT model and must match the size of the checkpoint for parameter loading. Generation supports one or more GPUs; Detectron2's inference sampler assigns every image to exactly one rank and rank 0 validates the merged artifact before saving it.
```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 python train_net.py\
      --num-gpus 4\
      --resume\
      --gen-labels\
      --config-file configs/vit_labeller.yaml\
      OUTPUT_DIR output/dino_label/test_vitl\
      DATASETS.TEST '("BDD_day_train",)'\
      SEMISUPNET.DINO_BBONE_MODEL dinov2_vitl14
```
`--num-gpus` must not exceed the number of entries in `CUDA_VISIBLE_DEVICES`. The visible physical GPUs are remapped to logical devices `cuda:0..N-1`, so keep `MODEL.DEVICE` set to `cuda` rather than a physical device number. Every rank must be able to read the same complete checkpoint; generation now verifies that the loaded teacher state is identical across ranks. The saved pickle is rejected if predictions are missing or if an `image_id` is duplicated. Multi-GPU and single-GPU inference should be semantically equivalent, although CUDA floating-point and NMS boundary cases may not be bitwise identical.

For a single GPU, use `CUDA_VISIBLE_DEVICES=0` with `--num-gpus 1`.

- Run `DINO Teacher` on the desired target domain. You may have to specify the correct path to the labeller annotations.
```shell
python train_net.py\
      --num-gpus 2\
      --resume\
      --config configs/vgg_city2bdd.yaml\
      SEMISUPNET.LABELER_TARGET_PSEUDOGT output/dino_label/test_vitl/predictions/BDD_day_train_dino_anno_vitl.pkl
```

## Expert-Teacher-Student (ETS) collaborative learning
On top of `DINO Teacher`, this repository implements the ETS framework from
*Expert-Teacher-Student Collaborative Learning for Domain Adaptive Object Detection* (CVPR 2026):

- **ETCT (label-level, Sec. 4.2)** — `dinoteacher/engine/collaborative_fusion.py`. The offline expert
  (VFM labeller) and online EMA teacher pseudo-labels are matched by IoU (`COLLAB_MATCH_IOU`) and split
  into consistent / inconsistent / unilateral detections, improving on the paper baseline:
  - *Consistent (matched, same class)*: boxes are fused with confidence **and** localization-quality
    weights `score^COLLAB_FUSION_ALPHA * quality^COLLAB_FUSION_BETA`. With
    `COLLAB_JITTER_QUALITY: True`, quality is estimated for **both** expert and teacher boxes by
    jittering each box, refining the jitters with the teacher ROI head (no NMS, one-to-one decode),
    and averaging the refined-vs-original IoU.
  - *Inconsistent (matched, different class)*: the fused soft class distribution is kept
    (`COLLAB_CLASS_MODE: "soft"`) and trained with soft-label cross-entropy via
    `FastRCNNSoftLabelOutputLayers` (wired into the `ROI_HEADS.LOSS: "CrossEntropy"` path).
    `COLLAB_CLASS_MODE: "epsilon"` instead reproduces the paper's Eq. (6) hard reassignment rule
    (`COLLAB_CLASS_DISCREPANCY_EPS: 0.15`).
  - *Unilateral (one side only)*: plain confidence filtering — expert boxes against
    `BBOX_THRESHOLD`, teacher boxes against the stricter `COLLAB_TEACHER_UNILATERAL_THRESHOLD`
    (paper delta' = 1.0).

  Enable with `SEMISUPNET.USE_COLLABORATIVE_LABELS: True` — this requires `LABELER_TARGET_PSEUDOGT`
  to be set, otherwise the expert branch is inactive and training falls back to teacher-only
  pseudo-labels.
- **ETJC (representation-level, Sec. 4.3)** — `dinoteacher/engine/prototype_align.py`. A 2-layer MLP
  prototype network maps ROI features to class prototypes (Eq. 9) accumulated in confidence-weighted
  EMA banks (Eq. 10). Cosine alignment losses (Eq. 11-13) align student target prototypes with the
  frozen expert bank (`loss_proto_es`), the teacher bank (`loss_proto_ts`), and align source/target
  student prototypes (`loss_proto_cd`). Enable with `SEMISUPNET.ETJC_ENABLE: True`; alignment starts
  at `ETJC_START_ITER` (paper: 25000) and expert prototypes freeze at `ETJC_EXPERT_FREEZE_ITER`.
  By default expert prototypes warm up online from expert pseudo-boxes pooled through the EMA teacher;
  pass offline-extracted prototypes via `ETJC_EXPERT_PROTOTYPES` to match the paper exactly.

Both modules are pre-configured in `configs/vgg_city2bdd.yaml`; the fusion and prototype math are unit
tested in `tests/test_collaborative_fusion.py` and `tests/test_prototype_align.py` (pure torch, no
Detectron2 required).



# Results and Weights
## DINO ViT Labellers
The DINO labellers are all trained on the original Cityscapes only. All results are mAP@.50.

|     Backbone     | Cityscapes |  Foggy Cityscapes  |  BDD100k  |  Weights  | Forward Pass Labels |
|:-:               |:-:         |:-:                 |:-:        |:-:        |:-:                     | 
| ViT-L            |61.3        |54.6                |45.7       | [link](https://drive.google.com/file/d/1JOq4_uCjBl6nYEB__L54QiL5iXTvn6BA/view?usp=drive_link)          | [FCS](https://drive.google.com/file/d/1oc5LIU7OxhFI5Cu2Rm2Uw2mBfqmrIVyF/view?usp=drive_link), [BDD](https://drive.google.com/file/d/1zstBlg-IJWO9SQ2sDwD2GfPi_f2nTylO/view?usp=drive_link) |
| ViT-G            |64.3        |58.8                |51.1       | [link](https://drive.google.com/file/d/1nIfAmzIcTf_ZtYWCYDsBanufFM-bdAW4/view?usp=drive_link)          | [FCS](https://drive.google.com/file/d/1VVBWFVr57f8llQvI5pRD3qbxG7TZi93v/view?usp=drive_link), [BDD](https://drive.google.com/file/d/1u4evLs6jPbwanVahECJG52hivTFVht10/view?usp=drive_link) |

## Student Models
The student models are trained on the source Cityscapes with ground truth before using the DINO labellers pseudo-labels on the target domain.

| Target Domain    | Backbone | Labeller Size | Align. Teacher | mAP@.50 | Weights | 
|:-:               |:-:       |:-:            |:-:             |:-:      |:-:      |
| Foggy Cityscapes | VGG      | ViT-G         | ViT-B          | 55.4    | [link](https://drive.google.com/file/d/1LbJevSZgdMAay576ykcESXQUeoNjrLt6/view?usp=drive_link)    |
| BDD100k          | VGG      | ViT-G         | ViT-B          | 47.8    | [link]https://drive.google.com/file/d/1EG-ldsKT5VjEck3Ke0uAACwWEOoeWrJe/view?usp=drive_link)         |

## Citation
If you use DINO Teacher in your research, please consider citing:
```
@article{lavoie2025large,
  title={Large Self-Supervised Models Bridge the Gap in Domain Adaptive Object Detection},
  author={Lavoie, Marc-Antoine and Mahmoud, Anas and Waslander, Steven L},
  journal={arXiv preprint arXiv:2503.23220},
  year={2025}
}
```

## License
`DINO Teacher` is released under the [Apache 2.0 license](./LICENSE). 
