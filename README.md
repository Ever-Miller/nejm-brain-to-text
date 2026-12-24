# Brain-to-Text: decoding intracortical speech with deep learning

Neural decoders that turn brain recordings of attempted speech into phoneme sequences, using the [Brain-to-Text '25](https://www.kaggle.com/competitions/brain-to-text-25) dataset. A team course project at the University of Arizona.

This is a fork of the UC Davis Neuroprosthetics Lab's code for Card et al. (2024). Their data loading, baseline model and training code are the starting point for this work, see [Credits](#credits). Their original README is kept in [README_UC_Davis.md](README_UC_Davis.md).

## The task

A participant with ALS attempted to speak 10,948 sentences over 45 recording days while four electrode arrays (256 electrodes) recorded his speech motor cortex. Every 20 ms there are two measurements per electrode, 512 numbers in total. The model has to turn that into a sequence of phonemes, without being told when each phoneme happens, so it is trained with CTC loss.

The main difficulty is that the signals drift from day to day.

## The models

| Model | How it models time | Parameters |
| --- | --- | --- |
| `gru` | UC Davis baseline: 5-layer GRU | 44.3M |
| `cnn` | None, each prediction sees a 280 ms window | 12.2M |
| `cnn_gru` | 4-layer GRU, sees everything so far | 20.5M |
| `cnn_transformer` | 4-layer Transformer, sees the whole sentence | 22.6M |

The last three are in [`model_training/my_train.py`](model_training/my_train.py) and share the same two first steps, so they only differ in how they model time:

1. **Day layer:** each recording day has its own linear layer that maps its features into a common space (from the UC Davis baseline).
2. **CNN:** each 280 ms window is treated as a stack of 8x8 electrode grids and passed through a small residual CNN.

## Results

**The comparison is being re-run.** The metric is phoneme error rate (PER): insertions, deletions and substitutions divided by the number of true phonemes, on the validation set.

| Model | PER |
| --- | --- |
| `gru` (UC Davis baseline) | to be measured, 10.1% in their README with longer training |
| `cnn_gru` | to be measured |
| `cnn_transformer` | to be measured |
| `cnn` | to be measured |

In the original project (December 2025) the CNN-GRU reached 14.3% PER. The logs of that run were not kept, and later the code was found to put the models on unequal footing, so all of them are being trained again under the same conditions:

- same data, batches, number of steps and augmentation for every model
- the Transformer no longer uses the GRU's dropout of 0.4, which is applied in many more places in a Transformer
- padding is hidden from the Transformer during validation as well as training
- 64 trials per update, as in the baseline (a misplaced setting had reduced this to 8)
- all of them have day layers, and the ablation replaces them with one shared layer instead of removing them

## Training

**On Kaggle (free GPUs):** import [`kaggle_train.ipynb`](kaggle_train.ipynb) into Kaggle and follow the steps at the top. It trains two models at a time, picks a training length that fits in the session, and produces the results table.

**On your own machine:** download the data with `download_data.py` or from [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85), then:

```bash
cd model_training
python train.py --model cnn_gru --data_dir ../data/hdf5_data_final
python my_eval.py ../runs/cnn_gru
```

It needs PyTorch, omegaconf, h5py, scipy, pandas and tqdm. Settings are in [`model_training/configs`](model_training/configs) and can be changed from the command line. The day-layer ablation, for example:

```bash
python train.py --model cnn_gru --name cnn_gru_shared_day model.shared_day_layer=true
```

If the GPU waits for data, `make_fast_copy.py` makes a copy of the dataset that is quicker to read. The notebook does this by itself.

Each run saves its log, settings, `metrics.csv` and `results.json` in `runs/`. Add `--resume` to continue a run that was cut off.

## Limitations

- **Electrode order.** The CNN assumes the 64 channels of each array are stored in grid order. The dataset notes don't say whether they are.
- **Not real-time.** The Transformer uses the whole sentence, so it can only decode after the sentence is finished. The GRU models could run live.
- **Not joined to the language model.** The phoneme-to-text model was trained separately on phoneme-text pairs, so there is no word error rate for the full pipeline.

## Credits

- **Phoneme decoders** (this branch): Ever Miller
- **Phoneme-to-text model** (`Wilsondev` branch): Wilson Sun
- **Dataset, baseline and original training code:** [Neuroprosthetics Lab, UC Davis](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)
- The 2026 rework of the training code (configs, fixes, resuming and the Kaggle notebook) was done with help from Claude (Anthropic).

> N. S. Card, M. Wairagkar, C. Iacobacci, et al. *An Accurate and Rapidly Calibrating Speech Neuroprosthesis.* New England Journal of Medicine, 391(7):609–618, 2024. [doi:10.1056/NEJMoa2314132](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132)

Time masking follows Feghhi et al., [*Time-Masked Transformers with Lightweight Test-Time Adaptation for Neural Speech Decoding*](https://arxiv.org/abs/2507.02800), 2025.
