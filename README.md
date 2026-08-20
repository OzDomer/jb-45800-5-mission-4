# Pet Facial Expression Classifier — Mission 4

Classifies pet photos into four facial expressions: **Angry / Other / Sad / happy**.

Dataset: [Pets Facial Expression](https://www.kaggle.com/datasets/anshtanwar/pets-facial-expression-dataset) (Kaggle) — committed in this repo under `data/`, as required.

**Final model: 94.84% validation accuracy** (4 classes — random chance is 25%, course target was 50%).

## Quick start (the grading flow)

```bash
pip install -r requirements.txt
python train.py      # trains and saves model.pt  (~4 min on our CPU)
python predict.py    # classifies every image in samples/ (foreign inputs)
```

Notes for the first run:
- `train.py` downloads the ImageNet ResNet-18 weights once (~45 MB) before epoch 1.
- Training prints **per-epoch wall-clock time and a total** — we added this
  instrumentation mid-project to keep real-time track of training cost and make
  sure a run never takes too long.
- `train.py` keeps the snapshot with the *best validation accuracy* as
  `model.pt` (not the last epoch), so overshooting on epochs never hurts.

## Repo layout

| Path | What it is |
|---|---|
| `data/<class>/...` | The full training material: 1,066 images, 4 classes (the Kaggle set's train/valid/test splits merged; a duplicate wrapper copy that ships in the zip was removed) |
| `samples/` | **Foreign inputs** for `predict.py` — never seen in training |
| `train.py` | Single-file trainer |
| `predict.py` | Single-file inference (a file or a folder; defaults to `samples/`) |

The 11 files in `samples/`:
- `angry_1.jpg` … `sad_2.jpg` — 8 images held out of `data/` before training; filenames state the true class so results are easy to verify.
- `web_happy_dog.jpeg`, `web_sad_cat.jpeg`, `web_shark.jpeg` — 3 photos taken from the open web, fully outside the dataset. The shark is a deliberate out-of-distribution stress test (there are no sharks in the training data — the "right" answer is arguably `Other`).

## The model

ResNet-18 pretrained on ImageNet (transfer learning), with its 1000-class head
replaced by a small classification head (`Linear 512→16 → ReLU → Linear 16→4`).
Stratified 80/20 train/validation split, Adam at lr=1e-4, light augmentation
(random crop + horizontal flip). The checkpoint stores the class names and the
exact preprocessing (image size, normalization), so inference always matches
training.

## The calibration story — branch by branch

Per the assignment, calibration was done in branches: **one knob per branch**,
model quality documented in each, and the best branch merged to `main`.
All branches are pushed.

| Branch | Change (one knob) | Epochs | Val accuracy | Train time |
|---|---|---|---|---|
| exp-1-baseline | frozen ResNet-18, 16-neuron head — deliberately modest start | 3 | 53.05% | ~1 min |
| exp-2-more-epochs | more epochs | 12 | 62.91% | ~3 min |
| exp-3-unfreeze | unfreeze backbone, lr **kept** at 1e-3 | 3 | **49.30%** | ~1 min |
| exp-4-lower-lr | lr → 1e-4 | 3 | 84.51% | 0.8 min |
| **exp-5-longer-finetune** | more epochs at the correct lr | 12 | **94.84%** | 4.0 min |
| exp-6-wider-head | head 16 → 256 neurons | 12 | 93.90% | 3.8 min |
| exp-7-partial-freeze | train only layer4 + head | 12 | 93.43% | **2.0 min** |
| exp-8-augmentation | rotation + color-jitter, longer run | 30 (stopped at 21) | 94.37% | ~8 min |

What each step taught us:

1. **exp-1 — baseline.** Frozen pretrained backbone as a feature extractor, tiny
   head, few epochs. 53% — above chance, not satisfying. A starting point to
   calibrate from.
2. **exp-2 — more epochs.** Same setup, 4× the epochs: 62.9%, but the curve
   flattens. Conclusion: the frozen backbone is the bottleneck — ImageNet
   features alone can't separate subtle expressions.
3. **exp-3 — unfreeze, wrong lr (controlled failure).** Making all 11.7M
   parameters trainable while keeping the lr that was tuned for a small random
   head. Epoch-1 validation loss exploded to **11.5** (accuracy ≈ chance): steps
   that big trample the pretrained features before the task can guide them.
   Finished *below* baseline. Lesson: unfreezing needs a smaller learning rate —
   not a smaller network.
4. **exp-4 — the fix.** One change vs exp-3: lr 1e-3 → 1e-4. Epoch-1 val loss
   starts sane (1.09) and accuracy jumps to 84.5%. The whole gain is
   attributable to step size.
5. **exp-5 — let it converge. 👑** Same config, 12 epochs: **94.84%**, peaking
   at epoch 8 — after which train accuracy hits 100% and val loss drifts up
   (overfitting begins; best-snapshot saving keeps epoch 8). This became the
   merged model.
6. **exp-6 — wider head (negative result).** 16 → 256 neurons: 93.9%. With
   train accuracy already at 100%, extra capacity had nothing left to fit —
   it only added room to memorize. Head width is not the bottleneck.
7. **exp-7 — partial freeze (trade-off).** Freeze conv1–layer3, train only
   layer4 + head: 93.4% at **half** the training time, with the most stable
   late-run val curve. A documented speed/accuracy trade-off; accuracy crown
   stays with exp-5.
8. **exp-8 — augmentation (data-side test).** After 5–7 plateaued with train
   at 100%, the model stopped being the constraint — the 853 training images
   did. Rotation + color-jitter delayed memorization (train needed 18 epochs to
   saturate instead of 8) but the val peak (94.37% @ epoch 13) didn't beat
   exp-5. Synthetic variety postpones overfitting; it doesn't raise the ceiling.

## Why exp-5 was merged

Best validation accuracy (94.84%), fast to reproduce (~4 min on CPU), and every
alternative direction — more capacity, fewer trainable parameters, stronger
augmentation — is documented as a branch that failed to beat it.

## Honest limitations

- **Sad is the hard class.** Sad and Angry pet faces share features (droopy
  eyes, lowered posture), and Sad images tend to be predicted as Angry. The
  web sad-cat photo in `samples/` is misclassified by the final model — kept
  there on purpose as evidence, not hidden.
- **Validation is probably slightly optimistic.** The dataset contains
  near-duplicate shots of the same pets; a random split can put siblings on
  both sides. The held-out `samples/` images are the harder, truer test.
- **~95% looks like this dataset's ceiling.** Three different configurations
  (exp-5/6/7/8) plateaued at 93–95% while fitting the training set perfectly.
  With ~1k images and subjectively-labeled expressions, further gains would
  come from **more and cleaner real data** — not from more tuning.
- Out-of-distribution inputs (like the shark) get plausible but unstable
  answers across retrainings — expected behavior for inputs far outside the
  training distribution.
