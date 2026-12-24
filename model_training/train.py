"""
Train one phoneme decoder.

    python train.py --model cnn_gru --data_dir ../data/hdf5_data_final

--model is the name of a file in configs/. Any setting can be changed from the command line:

    python train.py --model cnn_gru --name cnn_gru_shared_day model.shared_day_layer=true

Each run gets its own folder in runs/ with its log, settings, metrics.csv, results.json and checkpoints.
"""
import argparse
import os

from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))


def load_args(cli):
    args = OmegaConf.merge(
        OmegaConf.load(os.path.join(HERE, 'rnn_args.yaml')),
        OmegaConf.load(os.path.join(HERE, 'configs', 'shared.yaml')),
        OmegaConf.load(os.path.join(HERE, 'configs', f'{cli.model}.yaml')),
        OmegaConf.from_dotlist(cli.overrides),
    )
    args.dataset.dataset_dir = cli.data_dir
    args.output_dir = os.path.join(cli.runs_dir, cli.name or cli.model)
    args.checkpoint_dir = os.path.join(args.output_dir, 'checkpoint')
    args.resume = cli.resume
    args.max_hours = cli.max_hours

    # the learning rate follows the number of weight updates, so it always finishes its decay
    updates = args.num_training_batches // args.accumulation_steps
    args.lr_decay_steps = args.lr_decay_steps_day = updates
    args.lr_warmup_steps = args.lr_warmup_steps_day = min(1000, updates // 10)
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True, help='gru, cnn, cnn_gru or cnn_transformer')
    parser.add_argument('--data_dir', default=os.path.join(HERE, '..', 'data', 'hdf5_data_final'))
    parser.add_argument('--runs_dir', default=os.path.join(HERE, '..', 'runs'))
    parser.add_argument('--name', help='name of the run, the model name by default')
    parser.add_argument('--resume', action='store_true', help='continue this run if it was cut off')
    parser.add_argument('--max_hours', type=float, default=1000.0, help='stop cleanly after this long')
    parser.add_argument('--benchmark', type=int, metavar='N', help='only time N batches, then stop')
    parser.add_argument('overrides', nargs='*', help='settings to change, e.g. dataset.batch_size=16')
    cli = parser.parse_intermixed_args()
    if cli.benchmark:
        cli.name = f'benchmark_{cli.name or cli.model}'

    args = load_args(cli)
    if not os.path.isdir(args.dataset.dataset_dir):
        parser.error(f'No data at {args.dataset.dataset_dir}, set --data_dir')
    if os.path.exists(args.output_dir) and not cli.resume and not cli.benchmark:
        parser.error(f'{args.output_dir} already exists. Use --resume to continue it or --name for a new run')

    from rnn_trainer import BrainToTextDecoder_Trainer
    if cli.benchmark:
        import shutil
        shutil.rmtree(args.output_dir, ignore_errors=True)
        args.num_training_batches = max(args.num_training_batches, cli.benchmark + 1)
        BrainToTextDecoder_Trainer(args).benchmark(cli.benchmark)
        return

    trainer = BrainToTextDecoder_Trainer(args)
    OmegaConf.save(args, os.path.join(args.output_dir, 'args.yaml'))
    trainer.train()


if __name__ == '__main__':
    main()
