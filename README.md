# Pet Facial Expression Classifier

A model that looks at a photo of a pet and says which facial expression it
shows: **Angry / Other / Sad / happy**.

Dataset: [Pets Facial Expression](https://www.kaggle.com/datasets/anshtanwar/pets-facial-expression-dataset)
from Kaggle. The images are included in this repo under `data/`.

Final model: **94.84% validation accuracy** on 4 classes (random guessing
would get 25%).

## How to run

```bash
pip install -r requirements.txt
python train.py      # trains the model and saves model.pt (about 4 minutes on CPU)
python predict.py    # runs the model on every image in samples/
```

Good to know:
- The first time `train.py` runs, it downloads the pretrained ResNet-18
  weights (~45 MB). This happens once, before epoch 1.
- Training prints how long every epoch took, and the total time at the end,
  so you can follow the training cost in real time.
- `train.py` always saves the epoch with the best validation accuracy, not
  the last one. So even if training runs too long, the saved model is still
  the best version.

## Repo contents

| Path | What it is |
|---|---|
| `data/<class>/...` | The training images: 1,066 photos in 4 class folders. (The Kaggle zip contains the same images twice - I kept one copy and merged its train/valid/test folders together.) |
| `samples/` | Images the model never trained on, used by `predict.py` |
| `train.py` | The training script (one file) |
| `predict.py` | The prediction script (one file). Give it an image or a folder, or run it with nothing to use `samples/` |

The 11 files in `samples/`:
- `angry_1.jpg` through `sad_2.jpg` - 8 images that came with the dataset
  download. I set them aside instead of putting them in `data/`, so the model
  never sees them during training. Each filename says the real class, which
  makes it easy to check whether a prediction is right.
- `web_happy_dog.jpeg`, `web_sad_cat.jpeg`, `web_shark.jpeg` - 3 photos I
  added myself from the web. The shark is not a pet and appears nowhere in
  the dataset - it is there to see what the model does with something
  completely unfamiliar (the closest reasonable answer is `Other`).

## Try your own photo

Two ways to test the model on a photo of yours:

```bash
# option 1: give predict.py the path to the photo
python predict.py --input path/to/your-photo.jpg

# option 2: drop the photo into samples/ and run with no arguments
python predict.py
```

You can also point it at a whole folder and it will classify every image
inside: `python predict.py --input my_folder`. Supported formats: jpg, jpeg,
png, bmp, webp.

## The model

I use a ResNet-18 that was already trained on ImageNet (transfer learning),
and replace its last layer with a small head of my own
(`Linear 512 -> 16 -> ReLU -> Linear 16 -> 4`). The data is split 80/20 into
train/validation, with each class split evenly. The optimizer is Adam with
learning rate 1e-4, plus light augmentation (random crop and horizontal
flip). The saved model file also remembers the class names and the image
preprocessing, so `predict.py` always prepares images exactly like training
did.

## Calibration, branch by branch

I calibrated the training in branches: every branch changes one thing, the
result is written down, and at the end the best branch was merged into
`main`. All the branches are pushed.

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

What happened in each branch:

1. **Branch 1 - baseline.** The ResNet stays frozen and is only used as a
   feature extractor, with a small head on top, 3 epochs. Got 53% - better
   than guessing, but not good.
2. **Branch 2 - more epochs.** Same setup with 12 epochs: 62.9%, and the
   improvement was slowing down. The frozen ResNet was the limit - its
   general ImageNet features are not enough for telling apart subtle
   expressions.
3. **Branch 3 - unfreeze with the wrong learning rate.** I made the whole
   ResNet trainable but kept the learning rate from before (1e-3). In the
   first epoch the validation loss exploded to 11.5 and accuracy dropped to
   almost random. Steps that big destroy the pretrained weights before the
   model gets a chance to learn. It finished below the baseline. Lesson:
   after unfreezing, the learning rate has to go down.
4. **Branch 4 - lower the learning rate.** Only one change from branch 3:
   lr 1e-3 -> 1e-4. Now the first epoch already looks normal, and accuracy
   jumped to 84.5%. Since the learning rate was the only change, all of the
   improvement came from it.
5. **Branch 5 - train longer at the correct lr.** Same setup, 12 epochs:
   94.84%, with the best epoch at 8. After epoch 8 the model reached 100% on
   the training set and the validation loss started going up - classic
   overfitting. The script kept epoch 8. This is the version merged into
   `main`.
6. **Branch 6 - wider head.** 16 -> 256 neurons: 93.9%. The model was already
   at 100% on the training set, so more neurons had nothing new to learn -
   they only made memorizing easier. Head size was not the problem.
7. **Branch 7 - partial freeze.** Freeze most of the ResNet and train only
   the last block (layer4) and the head: 93.4%, in half the training time. A
   nice trade between speed and accuracy, but branch 5 was still more
   accurate.
8. **Branch 8 - augmentation.** After branches 5-7 all got stuck around
   93-95% with 100% on training, the problem was clearly not the model
   anymore - it was the amount of data (853 training images). Augmentation
   (random rotation and color changes) makes every epoch see slightly
   different images, so memorizing gets harder. It did work in that sense -
   the model needed 18 epochs to reach 100% on training instead of 8 - but
   the best validation score (94.37%) still did not pass branch 5. Making the
   images more varied delays the memorizing, but it does not add real new
   information.

## Why branch 5 was merged

It has the best validation accuracy, it trains in about 4 minutes, and every
other direction I tried - bigger head, fewer trainable parameters,
augmentation - is documented in its own branch and did not beat it.

## Limitations

- **Sad is the hardest class.** Sad and angry pet faces look similar (droopy
  eyes, low posture), so Sad images often get predicted as Angry. The
  sad-cat photo in `samples/` is one the final model gets wrong. I left it
  there on purpose and I am noting it here.
- **The validation score is probably a bit optimistic.** The dataset has some
  near-identical photos of the same pets, and a random split can put such a
  pair on both sides. The `samples/` images are the harder, more honest
  test.
- **Around 95% looks like the maximum for this dataset.** Several different
  setups (branches 5-8) all stopped at 93-95% while scoring 100% on the
  training set. With only ~1,000 images, and expression labels that are
  partly a matter of opinion, the real way to improve is more (and cleaner)
  data - not more tuning.
- On images that look nothing like the dataset (like the shark), the answers
  are reasonable but can change between retrainings. That is expected for
  inputs so far from the training data.
