# jb-45800-5-mission-4

Pet facial-expression classifier: **Angry / Other / Sad / happy**.
Dataset: [Pets Facial Expression](https://www.kaggle.com/datasets/anshtanwar/pets-facial-expression-dataset) (Kaggle), committed in this repo under `data/`.

## Run

```bash
pip install -r requirements.txt
python train.py      # trains and saves model.pt
python predict.py    # classifies every image in samples/ (foreign inputs)
```

## Repo layout

- `data/<class>/...` -- the full training material (4 classes, ~1,066 images)
- `samples/` -- **foreign inputs** for `predict.py`: images held out of `data/`,
  never seen during training. Filenames state the true class so results are
  easy to verify (e.g. `angry_1.jpg`).

## Model

ResNet-18 pretrained on ImageNet as a feature extractor, with a small custom
classification head. `train.py` keeps the snapshot with the best validation
accuracy as `model.pt`; `predict.py` rebuilds the architecture and loads it.

## Calibration results

| Branch | Architecture | Epochs | Best val accuracy | ~CPU train time |
|---|---|---|---|---|
| exp-1-baseline | frozen ResNet-18 + 16-neuron head | 3 | 53.05% | ~1 min |
| exp-2-more-epochs | frozen ResNet-18 + 16-neuron head | 12 | 62.91% | ~3 min |
| exp-3-unfreeze | UNFROZEN ResNet-18 + 16-neuron head (lr still 1e-3) | 3 | 49.30% | ~1 min |
| exp-4-lower-lr | UNFROZEN ResNet-18 + 16-neuron head, lr=1e-4 | 3 | 84.51% | 0.8 min (measured) |
| exp-5-longer-finetune | UNFROZEN ResNet-18 + 16-neuron head, lr=1e-4 | 12 | 94.84% | 4.0 min (measured) |
| exp-6-wider-head | UNFROZEN ResNet-18 + 256-neuron head, lr=1e-4 | 12 | 93.90% | 3.8 min (measured) |
| exp-7-partial-freeze | ResNet-18: only layer4 + 16-neuron head trainable, lr=1e-4 | 12 | 93.43% | 2.0 min (measured) |
| exp-8-augmentation | UNFROZEN ResNet-18 + 16-neuron head, lr=1e-4, rotation+color-jitter aug | 30 (stopped at 21) | 94.37% | ~8 min (stopped early) |
