"""
Makes a copy of the training and validation data that is much faster to read.

    python make_fast_copy.py <original hdf5_data_final folder> <new folder>

Reading the original files is slow enough on Kaggle to leave the GPUs waiting. The copy is
uncompressed, on the local disk, and stores the neural features as 16-bit numbers. The file format
stays the same, so everything else works with either folder.
"""
import os
import sys
import time
from multiprocessing import Pool

import h5py


def copy_file(paths):
    source, target = paths
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with h5py.File(source, 'r') as old, h5py.File(target + '.tmp', 'w') as new:
        for key in old:
            trial = new.create_group(key)
            trial.attrs.update(old[key].attrs)
            for name, values in old[key].items():
                values = values[:]
                trial.create_dataset(name, data=values.astype('float16') if name == 'input_features' else values)
    os.replace(target + '.tmp', target)


def main():
    source, target = sys.argv[1:3]
    start = time.time()
    jobs = []
    for session in sorted(os.listdir(source)):
        for split in ('train', 'val'):
            old, new = (os.path.join(folder, session, f'data_{split}.hdf5') for folder in (source, target))
            if os.path.exists(old) and not os.path.exists(new):
                jobs.append((old, new))
    with Pool(4) as pool:
        for i, _ in enumerate(pool.imap_unordered(copy_file, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} files copied, {time.time() - start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
