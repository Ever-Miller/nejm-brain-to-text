"""
my_eval.py
author: Ever Miller
Loads a trained decoder, reports its phoneme error rate (PER) and saves every prediction to a csv.

    python my_eval.py ../runs/cnn_gru --data_dir ../data/hdf5_data_final

Trials are decoded one at a time, so padding cannot affect the result.
"""
import argparse
import os

import h5py
import pandas as pd
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from data_augmentations import gauss_smooth
from evaluate_model_helpers import LOGIT_TO_PHONEME
from my_train import build_model
from rnn_trainer import edit_distance


def decode(model, features, day, args, device):
    """ Greedy CTC decoding of one trial: take the best phoneme per window, merge repeats, drop blanks """
    smoothing = args.dataset.data_transforms
    x = torch.from_numpy(features).float()[None].to(device)
    x = gauss_smooth(x, device, smoothing.smooth_kernel_std, smoothing.smooth_kernel_size)
    path = model(x, torch.tensor([day]))[0].argmax(dim=-1)
    return [p for p in torch.unique_consecutive(path).tolist() if p != 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', help='folder made by train.py')
    parser.add_argument('--data_dir', help='folder with the hdf5 files, the one used in training by default')
    parser.add_argument('--split', default='val', choices=['val', 'test'], help='test has no labels, so no PER')
    cli = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args = OmegaConf.load(os.path.join(cli.run_dir, 'args.yaml'))
    data_dir = cli.data_dir or args.dataset.dataset_dir

    model = build_model(args)
    checkpoint = torch.load(os.path.join(cli.run_dir, 'checkpoint', 'best_checkpoint'), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()

    rows = []
    for day, session in enumerate(tqdm(args.dataset.sessions, unit='session')):
        path = os.path.join(data_dir, session, f'data_{cli.split}.hdf5')
        if not os.path.exists(path):
            continue
        with h5py.File(path, 'r') as f, torch.no_grad():
            for key in sorted(f.keys()):
                trial = f[key]
                pred = decode(model, trial['input_features'][:], day, args, device)
                row = {'session': session, 'block': trial.attrs['block_num'], 'trial': trial.attrs['trial_num'],
                       'pred_phonemes': ' '.join(LOGIT_TO_PHONEME[p] for p in pred)}
                if cli.split == 'val':
                    true = trial['seq_class_ids'][:trial.attrs['seq_len']].tolist()
                    row.update(true_phonemes=' '.join(LOGIT_TO_PHONEME[p] for p in true),
                               edit_distance=edit_distance(pred, true), n_phonemes=len(true))
                rows.append(row)

    results = pd.DataFrame(rows)
    out_path = os.path.join(cli.run_dir, f'predictions_{cli.split}.csv')
    results.to_csv(out_path, index=False)

    if cli.split == 'val':
        for _, row in results.head(3).iterrows():
            print(f"\nTrue: {row.true_phonemes}\nPred: {row.pred_phonemes}")
        distance, phonemes = results.edit_distance.sum(), results.n_phonemes.sum()
        print(f'\nTotal edit distance: {distance}')
        print(f'Total phonemes:      {phonemes}')
        print(f'Phoneme error rate:  {100 * distance / phonemes:.2f}%')
    print(f'Predictions saved to {out_path}')


if __name__ == '__main__':
    main()
