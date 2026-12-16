# StrataKD

**Knowledge-distilled probabilistic stratigraphic depth estimation for fast geosteering inference.**

StrataKD estimates where a horizontal well's drill bit sits inside the rock layers, its true
vertical thickness (TVT), from the gamma-ray (GR) log measured along the well and a reference
log from a nearby vertical well (the *typewell*). A large ConvNeXt-Small U-Net teacher, trained
with a new multiscale slope loss, is distilled into a FastViT-SA12 student that is 4.4x smaller
and about 2x faster while matching the teacher's accuracy (4.98 vs 5.07 ft late-average RMSE,
within the seed-to-seed spread).

This repository is a minimal, self-contained implementation of the model described in the
manuscript *Knowledge-Distilled Probabilistic Stratigraphic Depth Estimation for Fast Geosteering
Inference* (S. Sambathkumar, G. Nair, Aadinarayanan R, G. Chandrasekhar, J. Anandakrishnan; IEEE
TGRS submission). It contains only the paper's model: no ablation switches, no alternative
architectures. It was extracted from the research pipeline and checked against it (see
[Faithfulness to the paper's pipeline](#faithfulness-to-the-papers-pipeline)).

---

## The problem

Geosteering keeps a horizontal well inside a thin productive layer, often only a few metres
thick, thousands of metres underground. The layer dips, warps and is offset by faults, so its
position ahead of the bit is unknown. Today a geologist matches the incoming GR log against the
typewell by eye. The task is ambiguous: similar GR values repeat at different depths, so one
GR pattern can fit several positions.

We cast it as **matching**. The unknown part of the well is cut into blocks of 32 rows, and for
every block the network scores **400 candidate depths** (anchor TVT +/- 100 ft in 0.5 ft steps).
Returning a full distribution per block, instead of a single number, keeps the ambiguity
visible, and that distribution is exactly what distillation transfers.

## Method

<p align="center"><code>well + typewell -> 16-channel 345 x 400 image -> U-Net -> softmax over 400 depths per block -> expected TVT -> smoothing</code></p>

1. **Input image** (`stratakd/data.py`). Each well becomes a fixed window: 1,024 known rows
   before the anchor (the last row with known TVT) and up to 10,000 rows after it, i.e.
   345 blocks x 400 candidate depths x 16 channels. The key channel is the **GR mismatch cost
   volume** |GR_well(block) - GR_typewell(depth)|, low wherever a depth is consistent with the
   measured GR (the same idea as cost volumes in stereo matching). Other channels carry block
   GR statistics (mean, spread, slope, a quadratic fit), the typewell itself, the known path
   and a geological prior.
2. **Typewell calibration.** The typewell was logged with a different tool, so its GR is pulled
   toward the well's own GR near the anchor (0.7 x pseudo-typewell + 0.3 x original).
3. **Geological prior** (`stratakd/geoprior.py`). The rock surface S = TVT + Z is extrapolated
   from the 12 nearest training wells with an anisotropic, robust weighted least-squares tilt
   fit. Alone it reaches 11.57 ft RMSE; as an input channel it is the most important single
   component (removing it costs +3.9 ft).
4. **Synthetic wells** (`stratakd/synthetic.py`). 85% of training samples get a new path stitched
   from segments of other wells' TVT changes, with the rock surface held fixed and GR re-rendered
   from the typewell plus a structured residual. Plus jitter, path reversal, stretching, tail
   cuts and channel/sequence masking. Removing synthetic wells costs +2.6 ft.
5. **Network** (`stratakd/model.py`). A U-Net with a pretrained encoder: a full-resolution
   residual stem, 2x4 pooling, the four encoder stages, and a bilinear decoder with skip
   connections. A 1x1 head gives one logit per block and depth; a softmax over depth and an
   expectation (soft-argmax) give the TVT offset.
6. **Teacher objective.** (4 L_align + L_reg + L_GR + 5 L_slope) / 60, where L_align is the
   cross-entropy to a Gaussian (sigma 1.25 ft) around the true depth, L_reg a Huber loss on the
   expected depth, L_GR the expected GR-mismatch penalty, and **L_slope** our multiscale slope
   loss: the error of the predicted change in depth over 16, 64 and 128 blocks. Per-block losses
   see a slow drift of the path only indirectly; the slope term penalises it directly.
7. **Post-processing.** The predicted surface TVT + Z is smoothed per well with a Savitzky-Golay
   filter (577 rows, order 1) and blended 72.6% toward the smoothed curve.

### The contribution: knowledge distillation of depth distributions

The teacher is a 53.6M-parameter ConvNeXt-Small U-Net. The deployed model is a **FastViT-SA12**
U-Net student (12.2M parameters after reparameterisation) trained with

    L_student = L_task (no slope term) + tau^2 * KL( softmax(z_teacher / tau) || softmax(z_student / tau) ),   tau = 2

over the 400 candidate depths of every block. The teacher is frozen and sees the same
augmented inputs, including synthetic wells.

Why this matters. A hard label tells the student only the true depth. The teacher's
distribution also says *which other depths were plausible*: where a GR pattern repeats, a good
teacher puts secondary mass on the repeats. Matching the softened distribution passes on that
structure, the "dark knowledge" of Hinton et al., in exactly the place where geosteering is
hard. Notably, the student is never given the slope loss itself; it gets the slope behaviour
only through the teacher's distributions.

Two separate speed-ups are reported separately: distillation makes the small model accurate,
and FastViT's **structural reparameterisation** (merging its 33 multi-branch training blocks
into plain convolutions) makes it about 1.4x faster at inference with an identical function.

## Results (paper, three seeds, 155 validation wells)

Late-average RMSE = mean validation RMSE over epochs 100-150 (the main metric; it avoids
picking a lucky checkpoint). Selected = smoothed RMSE at the checkpoint with the lowest raw
validation RMSE (optimistic, because it uses the validation wells for selection). Latency is
a batch-one FP32 U-Net forward pass on an RTX 5060 Laptop GPU, excluding input preparation.

| Model | Selected (ft) | Last (ft) | **Late avg (ft)** | Params | GPU latency |
|---|---|---|---|---|---|
| Geological prior only | - | - | 11.57 | - | - |
| ConvNeXt-Small teacher (slope loss) | 4.88 | 5.01 | **5.07 +/- 0.32** | 53.6M | 37.4-37.9 ms |
| FastViT-SA12, trained directly | 5.15 | 5.29 | **5.31 +/- 0.14** | 12.2M | - |
| **FastViT-SA12, distilled (StrataKD)** | **4.86** | **4.94** | **4.98 +/- 0.14** | **12.2M** | **18.1-19.7 ms** |

**How much distillation helps.** The same FastViT student goes from **5.31 to 4.98 ft**
(-0.335 ft on average; -0.25 / -0.30 / -0.45 ft on seeds 1/2/3). Pooled over the three seeds the
gain survives removing the 79 wells that contribute most to it (k* = 80 of 155) and wins 97.7%
of 2,000 well-level bootstrap resamples, the "consistent" evidence level in the paper. Distilling
from a teacher *without* the slope loss gives only -0.08 ft and is inconclusive, which suggests
that much of the gain comes from the slope-trained teacher (the paper treats this as suggestive:
the direct comparison of the two students is concentrated in a few wells).

**Deployment cost.** The distilled student matches the teacher (4.98 vs 5.07 ft, within the
seed-to-seed spread of 0.32 ft) with **4.4x fewer parameters, a 4.2x smaller checkpoint
(48 vs 205 MiB), about 2x lower latency and half the GPU memory** (183 vs 347 MiB).

**Ablations (teacher, one seed).** Without the geological prior channel: 8.91 ft (+3.9). Without
synthetic wells: 7.63 ft (+2.6). Without the GR-mismatch channel: no consistent effect.

Limitations, stated in the paper: the evaluation is retrospective (whole wells, with smoothing
that sees both sides of a point), the validation wells also selected checkpoints, geographic
independence of the split is not established, and two identical training runs differ by
0.10-0.13 ft, so differences below 0.10 ft are not resolved.

## Reproduction with this repository

Both models were retrained from scratch with this code (seed 1, 150 epochs, the same 618/155 well
split) on an RTX 3050 6 GB Laptop GPU with PyTorch 2.15. The metrics, logs and validation curves are
in `results/teacher_s1/` and `results/student_s1/`.

| Model (seed 1) | Selected (ft) | Last (ft) | **Late avg (ft)** | Picked epoch | Paper seed 1, late avg | Train time |
|---|---|---|---|---|---|---|
| Geological prior only | - | - | 11.57 | - | 11.57 | - |
| ConvNeXt-Small teacher (slope loss) | 4.69 | 4.79 | **4.86** | 105 | 5.01 | 4.6 h |
| FastViT-SA12 student, distilled | 4.98 | 5.03 | **5.07** | 125 | 4.92 | 2.8 h |

Both runs land within 0.15 ft of the paper's seed-1 runs, inside the run-to-run spread (two
identical runs differ by 0.10-0.13 ft, and students by up to 0.34 ft). The geological-prior
baseline matches exactly. On this single seed the student finishes 0.21 ft behind the teacher.
The paper's student-matches-teacher result is a three-seed mean, so one seed cannot confirm or
refute it.

Batch-one FP32 forward pass on the same RTX 3050 (`results/benchmark.txt`, median of 5 x 100 passes):
teacher 63.0 ms, student 30.9 ms, **2.0x faster**, the same ratio as the paper's RTX 5060
measurement. The student checkpoint is 47 MiB against 205 MiB for the teacher.

## Faithfulness to the paper's pipeline

The research pipeline this was extracted from is about 23,600 lines with hundreds of
configuration switches; this repository is about 1,500. Before training, the minimal code was
checked against the original on the real data:

- geological prior for all 773 wells: bit-identical (and the same 11.57 ft baseline);
- the 16-channel image, targets, target distributions and GR penalty map for all 155 validation
  wells: bit-identical;
- 3,000 synthetic training samples across all 618 training wells, with matched random streams:
  bit-identical;
- network initialisation, forward pass, every loss term, the distillation loss and FastViT
  reparameterisation: identical;
- 6-epoch teacher and student training runs on 20 wells: identical losses, validation curves
  and final scores.

The only intended differences: zero-probability options of the original configuration are gone,
and an unused 2,305-parameter auxiliary head (loss weight 0) is dropped, which is why the counts
printed here are 53,573,057 and 12,235,233 rather than the paper's 53,575,362 and 12,237,538.

## Usage

```bash
pip install -r requirements.txt
# put the ROGII competition files in data/train (see data/README.md)

python run.py teacher --seed 1 --out results/teacher_s1
python run.py student --seed 1 --teacher results/teacher_s1/model.pt --out results/student_s1
python benchmark.py results/teacher_s1/model.pt results/student_s1/model.pt --device cuda
```

Each run writes `model.pt`, `metrics.json` (selected / last / late-average RMSE, picked epoch,
geological-prior baseline, per-well summary, parameter count and the full validation curve),
`train.log` and the validation predictions. Use the teacher of the same seed for each student.
One run takes a few hours on a laptop GPU; `--epochs 1 --limit 16` is a quick smoke test.

## Repository layout

```
stratakd/config.py      every constant of the paper model
stratakd/geoprior.py    geological prior (anisotropic robust IDW least squares)
stratakd/data.py        typewell calibration, 16-channel image, targets, GR penalty
stratakd/synthetic.py   synthetic wells and augmentation
stratakd/model.py       U-Net with ConvNeXt-Small or FastViT-SA12 encoder
stratakd/train.py       losses, distillation, EMA training loop, evaluation, metrics
run.py                  train + score the teacher or the student
benchmark.py            parameters and latency
results/                metrics of the runs in this repository
```

## Acknowledgements

Built on the 0801_V2 configuration of the first-place solution to the ROGII Wellbore Geology
Prediction competition (candidate grid, windowing, calibration, geological prior, synthetic
wells and the ConvNeXt-Small U-Net). The slope loss and the cross-architecture distillation
are the additions studied in the paper.
