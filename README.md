# Pet Facial Expression Classifier

A ResNet-18 based image classifier that labels pet photos with one of four
facial expressions: **Angry / Other / Sad / happy**.

Dataset: [Pets Facial Expression](https://www.kaggle.com/datasets/anshtanwar/pets-facial-expression-dataset)
(Kaggle), included in this repository under `data/`.

Final model: **94.84% validation accuracy** on 4 classes (random-chance
baseline: 25%).

## Getting started

```bash
pip install -r requirements.txt
python train.py      # trains and saves model.pt (about 4 minutes on CPU)
python predict.py    # classifies every image in samples/
```

Notes:
- The first `train.py` run downloads the pretrained ResNet-18 weights (~45 MB)
  once, before epoch 1.
- Training prints the wall-clock time of every epoch and a total at the end,
  to keep track of training cost in real time.
- `train.py` keeps the snapshot with the best *validation* accuracy as
  `model.pt` (not the last epoch), so a long run never degrades the saved
  model.

## Repository layout

| Path | Contents |
|---|---|
| `data/<class>/...` | Training material: 1,066 images across 4 class folders (the dataset's train/valid/test splits merged; a duplicate wrapper copy that ships in the Kaggle zip was removed) |
| `samples/` | Inputs the model has never seen, used by `predict.py` |
| `train.py` | Single-file training script |
| `predict.py` | Single-file inference script (accepts a file or a folder; defaults to `samples/`) |

The 11 files in `samples/`:
- `angry_1.jpg` through `sad_2.jpg` - 8 images that came with the dataset
  download. I set them aside instead of putting them in `data/`, so the model
  never sees them during training. Each filename says the real class, which
  makes it easy to check whether a prediction is right.
- `web_happy_dog.jpeg`, `web_sad_cat.jpeg`, `web_shark.jpeg` - 3 photos I
  added myself from the web. The shark is not a pet and appears nowhere in
  the dataset - it is there to see what the model does with something
  completely unfamiliar (the closest reasonable answer is `Other`).

## Model

ResNet-18 pretrained on ImageNet (transfer learning), with its 1000-class
output layer replaced by a small classification head
(`Linear 512 -> 16 -> ReLU -> Linear 16 -> 4`). Training uses a stratified
80/20 train/validation split, Adam at lr=1e-4, and light augmentation (random
crop and horizontal flip). The checkpoint stores the class names and the exact
preprocessing (image size, normalization), so inference always matches
training.

## Calibration, branch by branch

Calibration was done in branches: one change per branch, the resulting model
quality recorded, and the best branch merged into `main`. All branches are
pushed.

| Branch | Change | Epochs | Val accuracy | Train time |
|---|---|---|---|---|
| exp-1-baseline | frozen ResNet-18, 16-neuron head - modest starting point | 3 | 53.05% | ~1 min |
| exp-2-more-epochs | more epochs | 12 | 62.91% | ~3 min |
| exp-3-unfreeze | unfreeze backbone, lr kept at 1e-3 | 3 | 49.30% | ~1 min |
| exp-4-lower-lr | lr lowered to 1e-4 | 3 | 84.51% | 0.8 min |
| exp-5-longer-finetune | more epochs at the correct lr | 12 | **94.84%** | 4.0 min |
| exp-6-wider-head | head widened 16 -> 256 neurons | 12 | 93.90% | 3.8 min |
| exp-7-partial-freeze | only layer4 + head trainable | 12 | 93.43% | 2.0 min |
| exp-8-augmentation | rotation + color-jitter, longer run | 30 (stopped at 21) | 94.37% | ~8 min |

What each branch showed:

1. **Branch 1 - baseline.** Frozen pretrained backbone as a feature extractor,
   small head, few epochs. 53% - above chance, not good enough. A starting
   point to calibrate from.
2. **Branch 2 - more epochs.** Same setup, 4x the epochs: 62.9%, but the curve
   flattens. The frozen backbone is the bottleneck - generic ImageNet features
   alone cannot separate subtle expressions.
3. **Branch 3 - unfreeze at the wrong learning rate.** All 11.7M parameters
   made trainable while keeping the lr that suited a small randomly-initialized
   head. Epoch-1 validation loss jumped to 11.5 (accuracy near chance): steps
   that large overwrite the pretrained features before the task can guide
   them. Finished below the baseline. Conclusion: unfreezing requires a
   smaller learning rate, not a smaller network.
4. **Branch 4 - lower learning rate.** One change relative to branch 3:
   lr 1e-3 -> 1e-4. Epoch-1 validation loss starts at a normal 1.09 and
   accuracy reaches 84.5%. The entire gain is attributable to step size.
5. **Branch 5 - longer training at the correct lr.** Same configuration, 12
   epochs: 94.84%, peaking at epoch 8. After that, train accuracy reaches 100%
   and validation loss drifts upward (overfitting begins; best-snapshot saving
   keeps epoch 8). This is the configuration merged into `main`.
6. **Branch 6 - wider head.** 16 -> 256 neurons: 93.9%. With train accuracy
   already at 100%, extra capacity had nothing left to fit and only added room
   to memorize. Head width is not the bottleneck.
7. **Branch 7 - partial freeze.** conv1 through layer3 frozen, only layer4 and
   the head trainable: 93.4% at half the training time, with the most stable
   late-run validation curve. A useful speed/accuracy trade-off, but branch 5
   keeps the accuracy lead.
8. **Branch 8 - augmentation.** After branches 5-7 plateaued with train
   accuracy at 100%, the model stopped being the constraint - the 853 training
   images did. Rotation and color-jitter delayed memorization (train accuracy
   took 18 epochs to saturate instead of 8), but the validation peak (94.37%
   at epoch 13) did not beat branch 5. Synthetic variety postpones overfitting;
   it does not raise the ceiling.

## Model selection

Branch 5 was merged into `main`: the highest validation accuracy, a ~4-minute
training run, and every alternative direction - more head capacity, fewer
trainable parameters, stronger augmentation - recorded as a branch that did
not improve on it.

## Limitations

- **Sad is the hardest class.** Sad and Angry pet faces share features (droopy
  eyes, lowered posture), and Sad images tend to be predicted as Angry. The
  web sad-cat photo in `samples/` is misclassified by the final model; it is
  left there deliberately and documented here.
- **Validation is probably slightly optimistic.** The dataset contains
  near-duplicate shots of the same pets; a random split can place siblings on
  both sides. The held-out `samples/` images are the harder, truer test.
- **~95% appears to be this dataset's ceiling.** Several different
  configurations (branches 5-8) plateaued at 93-95% while fitting the training
  set perfectly. With about 1,000 images and subjectively-labeled expressions,
  further gains would come from more and cleaner real data rather than from
  additional tuning.
- Out-of-distribution inputs (such as the shark) receive plausible but
  unstable answers across retrainings - expected behavior for inputs far
  outside the training distribution.
