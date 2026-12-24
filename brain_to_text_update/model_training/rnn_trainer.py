import torch 
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
import random
import time
import os
import numpy as np
import math
import pathlib
import logging
import sys
import json
import csv

from dataset import BrainToTextDataset, train_test_split_indicies
from data_augmentations import gauss_smooth

from omegaconf import OmegaConf

torch.set_float32_matmul_precision('high') # makes float32 matmuls faster on some GPUs
torch.backends.cudnn.deterministic = True # makes training more reproducible
torch._dynamo.config.cache_size_limit = 64

from my_train import build_model, CnnTransformerDecoder
from evaluate_model_helpers import LOGIT_TO_PHONEME


def edit_distance(a, b):
    ''' Fewest insertions, deletions and substitutions that turn sequence a into b '''
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1]


class BrainToTextDecoder_Trainer:
    """
    This class will initialize and train a brain-to-text phoneme decoder
    
    Written by Nick Card and Zachery Fogg with reference to Stanford NPTL's decoding function
    Changed by Ever Miller: models are chosen in the config, padding masks, time masking, float16 support,
    gradient accumulation, resuming, and results saved at every validation step
    """

    def __init__(self, args):
        '''
        args : dictionary of training arguments
        '''

        # Trainer fields
        self.args = args
        self.logger = None 
        self.device = None
        self.model = None
        self.optimizer = None
        self.learning_rate_scheduler = None
        self.ctc_loss = None 

        self.best_val_PER = torch.inf # track best PER for checkpointing
        self.best_val_loss = torch.inf # track best loss for checkpointing
        self.best = None # results of the best validation step so far

        self.train_dataset = None 
        self.val_dataset = None 
        self.train_loader = None 
        self.val_loader = None 

        self.transform_args = self.args['dataset']['data_transforms']

        # Continue an earlier run if it left a checkpoint behind
        self.start_batch = 0
        self.seconds_trained = 0.0
        self.last_checkpoint_path = os.path.join(self.args['checkpoint_dir'], 'last_checkpoint')
        resuming = self.args.get('resume', False) and os.path.exists(self.last_checkpoint_path)

        # Create output directory
        if args['mode'] == 'train':
            os.makedirs(self.args['output_dir'], exist_ok=resuming)

        # Create checkpoint directory
        if args['save_best_checkpoint'] or args['save_all_val_steps'] or args['save_final_model']: 
            os.makedirs(self.args['checkpoint_dir'], exist_ok=resuming)

        # Set up logging
        self.logger = logging.getLogger(__name__)
        for handler in self.logger.handlers[:]:  # make a copy of the list
            self.logger.removeHandler(handler)
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter(fmt='%(asctime)s: %(message)s')        

        if args['mode']=='train':
            # During training, save logs to file in output directory
            fh = logging.FileHandler(str(pathlib.Path(self.args['output_dir'],'training_log')))
            fh.setFormatter(formatter)
            self.logger.addHandler(fh)

        # Always print logs to stdout
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        self.logger.addHandler(sh)

        # Configure device pytorch will use 
        if torch.cuda.is_available():
            gpu_num = self.args.get('gpu_number', 0)
            try:
                gpu_num = int(gpu_num)
            except ValueError:
                self.logger.warning(f"Invalid gpu_number value: {gpu_num}. Using 0 instead.")
                gpu_num = 0

            max_gpu_index = torch.cuda.device_count() - 1
            if gpu_num > max_gpu_index:
                self.logger.warning(f"Requested GPU {gpu_num} not available. Using GPU 0 instead.")
                gpu_num = 0

            try:
                self.device = torch.device(f"cuda:{gpu_num}")
                test_tensor = torch.tensor([1.0]).to(self.device)
                test_tensor = test_tensor * 2
            except Exception as e:
                self.logger.error(f"Error initializing CUDA device {gpu_num}: {str(e)}")
                self.logger.info("Falling back to CPU")
                self.device = torch.device("cpu")
        else:
            self.device = torch.device("cpu")

        self.logger.info(f'Using device: {self.device}')



        # Set seed if provided 
        if self.args['seed'] != -1:
            np.random.seed(self.args['seed'])
            random.seed(self.args['seed'])
            torch.manual_seed(self.args['seed'])

        # Initialize the model named in the config
        self.model = build_model(self.args)

        self.logger.info(f"Initialized {self.args['model']['type']} model")

        self.logger.info(self.model)

        # Log how many parameters are in the model
        total_params = sum(p.numel() for p in self.model.parameters())
        self.logger.info(f"Model has {total_params:,} parameters")

        # Determine how many day-specific parameters are in the model
        day_params = 0
        for name, param in self.model.named_parameters():
            if 'day' in name:
                day_params += param.numel()
        
        self.logger.info(f"Model has {day_params:,} day-specific parameters | {((day_params / total_params) * 100):.2f}% of total parameters")

        # Create datasets and dataloaders
        train_file_paths = [os.path.join(self.args["dataset"]["dataset_dir"],s,'data_train.hdf5') for s in self.args['dataset']['sessions']]
        val_file_paths = [os.path.join(self.args["dataset"]["dataset_dir"],s,'data_val.hdf5') for s in self.args['dataset']['sessions']]

        # Ensure that there are no duplicate days
        if len(set(train_file_paths)) != len(train_file_paths):
            raise ValueError("There are duplicate sessions listed in the train dataset")
        if len(set(val_file_paths)) != len(val_file_paths):
            raise ValueError("There are duplicate sessions listed in the val dataset")

        # Split trials into train and test sets
        train_trials, _ = train_test_split_indicies(
            file_paths = train_file_paths, 
            test_percentage = 0,
            seed = self.args['dataset']['seed'],
            bad_trials_dict = None,
            )
        _, val_trials = train_test_split_indicies(
            file_paths = val_file_paths, 
            test_percentage = 1,
            seed = self.args['dataset']['seed'],
            bad_trials_dict = None,
            )

        # Save dictionaries to output directory to know which trials were train vs val 
        with open(os.path.join(self.args['output_dir'], 'train_val_trials.json'), 'w') as f: 
            json.dump({'train' : train_trials, 'val': val_trials}, f)

        # Determine if a only a subset of neural features should be used
        feature_subset = None
        if ('feature_subset' in self.args['dataset']) and self.args['dataset']['feature_subset'] != None: 
            feature_subset = self.args['dataset']['feature_subset']
            self.logger.info(f'Using only a subset of features: {feature_subset}')
            
        # Find out how far an earlier run got
        checkpoint = None
        if resuming:
            checkpoint = torch.load(self.last_checkpoint_path, map_location='cpu', weights_only=False)
            self.start_batch = checkpoint['next_batch']

        # train dataset and dataloader
        self.train_dataset = BrainToTextDataset(
            trial_indicies = train_trials,
            split = 'train',
            days_per_batch = self.args['dataset']['days_per_batch'],
            n_batches = self.args['num_training_batches'],
            batch_size = self.args['dataset']['batch_size'],
            must_include_days = None,
            random_seed = self.args['dataset']['seed'],
            feature_subset = feature_subset
            )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size = None, # Dataset.__getitem__() already returns batches
            # the batches are decided in advance from the seed, so a resumed run picks up with the
            # batches it had not seen yet, and every model trains on the same ones
            sampler = range(self.start_batch, self.args['num_training_batches']),
            num_workers = self.args['dataset']['num_dataloader_workers'],
            pin_memory = self.device.type == 'cuda'
        )

        # val dataset and dataloader
        self.val_dataset = BrainToTextDataset(
            trial_indicies = val_trials, 
            split = 'test',
            days_per_batch = None,
            n_batches = None,
            batch_size = self.args['dataset']['batch_size'],
            must_include_days = None,
            random_seed = self.args['dataset']['seed'],
            feature_subset = feature_subset   
            )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size = None, # Dataset.__getitem__() already returns batches
            shuffle = False, 
            num_workers = 0,
            pin_memory = self.device.type == 'cuda'
        )

        self.logger.info("Successfully initialized datasets")

        # Create optimizer, learning rate scheduler, and loss
        self.optimizer = self.create_optimizer()

        if self.args['lr_scheduler_type'] == 'linear':
            self.learning_rate_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer = self.optimizer,
                start_factor = 1.0,
                end_factor = self.args['lr_min'] / self.args['lr_max'],
                total_iters = self.args['lr_decay_steps'],
            )
        elif self.args['lr_scheduler_type'] == 'cosine':
            self.learning_rate_scheduler = self.create_cosine_lr_scheduler(self.optimizer)
        
        else:
            raise ValueError(f"Invalid learning rate scheduler type: {self.args['lr_scheduler_type']}")
        
        self.ctc_loss = torch.nn.CTCLoss(blank = 0, reduction = 'none', zero_infinity = True)

        # Set rnn and/or input layers to not trainable if specified 
        for name, param in self.model.named_parameters():
            if not self.args['model']['rnn_trainable'] and 'gru' in name:
                param.requires_grad = False

            elif not self.args['model']['input_network']['input_trainable'] and 'day' in name:
                param.requires_grad = False

        # Send model to device 
        self.model.to(self.device)

        # Mixed precision. bfloat16 is simplest, but older GPUs such as Kaggle's T4 don't support it
        # in hardware. Those use float16, which needs a gradient scaler so small gradients don't become zero
        self.use_amp = self.args['use_amp'] and self.device.type == 'cuda'
        self.amp_dtype = torch.float32
        if self.use_amp:
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        self.scaler = torch.amp.GradScaler('cuda', enabled = self.amp_dtype == torch.float16)
        self.logger.info(f'Mixed precision: {self.amp_dtype if self.use_amp else "off"}')

        if checkpoint is not None:
            self.resume_from(checkpoint)

    def create_optimizer(self):
        '''
        Create the optimizer with special param groups 

        Biases and day weights should not be decayed

        Day weights should have a separate learning rate
        '''
        bias_params = [p for name, p in self.model.named_parameters() if 'gru.bias' in name or 'out.bias' in name]
        day_params = [p for name, p in self.model.named_parameters() if 'day_' in name]
        other_params = [p for name, p in self.model.named_parameters() if 'day_' not in name and 'gru.bias' not in name and 'out.bias' not in name]

        if len(day_params) != 0:
            param_groups = [
                    {'params' : bias_params, 'weight_decay' : 0, 'group_type' : 'bias'},
                    {'params' : day_params, 'lr' : self.args['lr_max_day'], 'weight_decay' : self.args['weight_decay_day'], 'group_type' : 'day_layer'},
                    {'params' : other_params, 'group_type' : 'other'}
                ]
        else: 
            param_groups = [
                    {'params' : bias_params, 'weight_decay' : 0, 'group_type' : 'bias'},
                    {'params' : other_params, 'group_type' : 'other'}
                ]
            
        optim = torch.optim.AdamW(
            param_groups,
            lr = self.args['lr_max'],
            betas = (self.args['beta0'], self.args['beta1']),
            eps = self.args['epsilon'],
            weight_decay = self.args['weight_decay'],
            fused = self.device.type == 'cuda'
        )

        return optim 

    def create_cosine_lr_scheduler(self, optim):
        lr_max = self.args['lr_max']
        lr_min = self.args['lr_min']
        lr_decay_steps = self.args['lr_decay_steps']

        lr_max_day =  self.args['lr_max_day']
        lr_min_day = self.args['lr_min_day']
        lr_decay_steps_day = self.args['lr_decay_steps_day']

        lr_warmup_steps = self.args['lr_warmup_steps']
        lr_warmup_steps_day = self.args['lr_warmup_steps_day']

        def lr_lambda(current_step, min_lr_ratio, decay_steps, warmup_steps):
            '''
            Create lr lambdas for each param group that implement cosine decay

            Different lr lambda decaying for day params vs rest of the model
            '''
            # Warmup phase
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            
            # Cosine decay phase
            if current_step < decay_steps:
                progress = float(current_step - warmup_steps) / float(
                    max(1, decay_steps - warmup_steps)
                )
                cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
                # Scale from 1.0 to min_lr_ratio
                return max(min_lr_ratio, min_lr_ratio + (1 - min_lr_ratio) * cosine_decay)
            
            # After cosine decay is complete, maintain min_lr_ratio
            return min_lr_ratio

        if len(optim.param_groups) == 3:
            lr_lambdas = [
                lambda step: lr_lambda(
                    step, 
                    lr_min / lr_max, 
                    lr_decay_steps, 
                    lr_warmup_steps), # biases 
                lambda step: lr_lambda(
                    step, 
                    lr_min_day / lr_max_day, 
                    lr_decay_steps_day,
                    lr_warmup_steps_day, 
                    ), # day params
                lambda step: lr_lambda(
                    step, 
                    lr_min / lr_max, 
                    lr_decay_steps, 
                    lr_warmup_steps), # rest of model weights
            ]
        elif len(optim.param_groups) == 2:
            lr_lambdas = [
                lambda step: lr_lambda(
                    step, 
                    lr_min / lr_max, 
                    lr_decay_steps, 
                    lr_warmup_steps), # biases 
                lambda step: lr_lambda(
                    step, 
                    lr_min / lr_max, 
                    lr_decay_steps, 
                    lr_warmup_steps), # rest of model weights
            ]
        else:
            raise ValueError(f"Invalid number of param groups in optimizer: {len(optim.param_groups)}")
        
        return LambdaLR(optim, lr_lambdas, -1)
        
    def save_best_model(self):
        '''
        Save the weights and settings of the best model so far, this is what my_eval.py loads
        '''
        torch.save({
            'model_state_dict' : self.model.state_dict(),
            'val_PER' : self.best_val_PER,
            'val_loss' : self.best_val_loss,
        }, os.path.join(self.args['checkpoint_dir'], 'best_checkpoint'))
        self.logger.info("Saved new best model")

    def save_last_checkpoint(self, next_batch, seconds_trained):
        '''
        Save everything needed to continue this run later
        '''
        checkpoint = {
            'model_state_dict' : self.model.state_dict(),
            'optimizer_state_dict' : self.optimizer.state_dict(),
            'scheduler_state_dict' : self.learning_rate_scheduler.state_dict(),
            'scaler_state_dict' : self.scaler.state_dict(),
            'next_batch' : next_batch,
            'seconds_trained' : seconds_trained,
            'best' : self.best,
            'best_val_PER' : self.best_val_PER,
            'best_val_loss' : self.best_val_loss,
        }
        # write to a temporary file first, so a crash can't leave a half-written checkpoint
        torch.save(checkpoint, self.last_checkpoint_path + '.tmp')
        os.replace(self.last_checkpoint_path + '.tmp', self.last_checkpoint_path)

    def resume_from(self, checkpoint):
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.learning_rate_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        self.seconds_trained = checkpoint['seconds_trained']
        self.best = checkpoint['best']
        self.best_val_PER = checkpoint['best_val_PER']
        self.best_val_loss = checkpoint['best_val_loss']
        self.logger.info(f"Resuming at batch {self.start_batch} with best val PER {self.best_val_PER:.4f}")

    def run_model(self, features, n_time_steps, day_indicies):
        '''
        Run the model on a padded batch. Training and validation both go through here so that
        padding is always handled the same way. Returns the logits and the number of real windows per trial.
        '''
        patch_size, patch_stride = self.args['model']['patch_size'], self.args['model']['patch_stride']
        n_windows = ((n_time_steps - patch_size) // patch_stride + 1).to(torch.int32)

        # the Transformer looks at every window at once, so it has to be told which ones are padding.
        # The other models only look backwards and never reach it
        if isinstance(self.model, CnnTransformerDecoder):
            max_windows = (features.shape[1] - patch_size) // patch_stride + 1
            padding_mask = torch.arange(max_windows, device=features.device)[None] >= n_windows[:, None]
            logits = self.model(features, day_indicies, padding_mask)
        else:
            logits = self.model(features, day_indicies)

        return logits, n_windows

    def transform_data(self, features, n_time_steps, mode = 'train'):
        '''
        Apply various augmentations and smoothing to data
        Performing augmentations is much faster on GPU than CPU
        '''

        data_shape = features.shape
        batch_size = data_shape[0]
        channels = data_shape[-1]

        # We only apply these augmentations in training
        if mode == 'train':
            # add static gain noise 
            if self.transform_args['static_gain_std'] > 0:
                warp_mat = torch.tile(torch.unsqueeze(torch.eye(channels), dim = 0), (batch_size, 1, 1))
                warp_mat += torch.randn_like(warp_mat, device=self.device) * self.transform_args['static_gain_std']

                features = torch.matmul(features, warp_mat)

            # add white noise
            if self.transform_args['white_noise_std'] > 0:
                features += torch.randn(data_shape, device=self.device) * self.transform_args['white_noise_std']

            # add constant offset noise 
            if self.transform_args['constant_offset_std'] > 0:
                features += torch.randn((batch_size, 1, channels), device=self.device) * self.transform_args['constant_offset_std']

            # add random walk noise
            if self.transform_args['random_walk_std'] > 0:
                features += torch.cumsum(torch.randn(data_shape, device=self.device) * self.transform_args['random_walk_std'], dim =self.transform_args['random_walk_axis'])

            # randomly cutoff part of the data timecourse
            if self.transform_args['random_cut'] > 0:
                cut = np.random.randint(0, self.transform_args['random_cut'])
                features = features[:, cut:, :]
                n_time_steps = n_time_steps - cut

        # Apply Gaussian smoothing to data 
        # This is done in both training and validation
        if self.transform_args['smooth_data']:
            features = gauss_smooth(
                inputs = features, 
                device = self.device,
                smooth_kernel_std = self.transform_args['smooth_kernel_std'],
                smooth_kernel_size= self.transform_args['smooth_kernel_size'],
                )

        # Time masking: hide random stretches of each trial so the model can't rely on any one moment.
        # Based on Feghhi et al. 2025, https://arxiv.org/abs/2507.02800
        n_masks = self.transform_args.get('time_mask_n', 0)
        if mode == 'train' and n_masks > 0:
            lengths = n_time_steps[:, None].float()
            widths = torch.rand(batch_size, n_masks, device=self.device) * self.transform_args['time_mask_max_frac'] * lengths
            starts = torch.rand(batch_size, n_masks, device=self.device) * (lengths - widths)
            t = torch.arange(features.shape[1], device=self.device)[None, None]
            hidden = ((t >= starts[..., None]) & (t < (starts + widths)[..., None])).any(dim=1)
            features = features.masked_fill(hidden[..., None], 0.0)
        
        return features, n_time_steps

    def train(self):
        '''
        Train the model. Every validation step adds a line to metrics.csv and updates results.json,
        so the results survive even if the session is cut off.
        '''
        n_batches = self.args['num_training_batches']
        accumulation_steps = self.args.get('accumulation_steps', 1)
        max_seconds = self.args.get('max_hours', 1e9) * 3600
        session_start = time.time()
        seconds_before = self.seconds_trained

        self.model.train()
        self.optimizer.zero_grad()
        train_losses = []
        grad_norm = 0.0

        for i, batch in enumerate(self.train_loader, start=self.start_batch):

            features = batch['input_features'].to(self.device)
            labels = batch['seq_class_ids'].to(self.device)
            n_time_steps = batch['n_time_steps'].to(self.device)
            phone_seq_lens = batch['phone_seq_lens'].to(self.device)
            day_indicies = batch['day_indicies']

            with torch.autocast(device_type = self.device.type, enabled = self.use_amp, dtype = self.amp_dtype):

                # Apply augmentations to the data
                features, n_time_steps = self.transform_data(features, n_time_steps, 'train')
                logits, n_windows = self.run_model(features, n_time_steps, day_indicies)

            # Calculate CTC loss, in full precision
            loss = self.ctc_loss(
                log_probs = torch.permute(logits.float().log_softmax(2), [1, 0, 2]),
                targets = labels,
                input_lengths = n_windows,
                target_lengths = phone_seq_lens
            ).mean()

            self.scaler.scale(loss / accumulation_steps).backward()
            train_losses.append(loss.item())

            # Update the weights once enough batches have been added up
            if (i + 1) % accumulation_steps == 0 or i + 1 == n_batches:
                self.scaler.unscale_(self.optimizer)
                if self.args['grad_norm_clip_value'] > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                               max_norm = self.args['grad_norm_clip_value']).item()
                # the scaler skips this step by itself if a gradient overflowed
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scaler.get_scale() >= scale_before:
                    self.learning_rate_scheduler.step()
                self.optimizer.zero_grad()

            # Log training progress
            if i % self.args['batches_per_train_log'] == 0:
                self.logger.info(f'Train batch {i}: loss: {loss.item():.2f} grad norm: {grad_norm:.2f} '
                                 f'time: {(time.time() - session_start) / (i - self.start_batch + 1):.3f} s/batch')

            # Validate every so often and at the very end
            finished = i + 1 == n_batches
            if (i + 1) % self.args['batches_per_val_step'] == 0 or finished:
                val_metrics = self.validation(self.val_loader)
                self.model.train()
                self.seconds_trained = seconds_before + time.time() - session_start
                self.record_validation(i + 1, np.mean(train_losses), val_metrics, finished)
                train_losses = []
                self.save_last_checkpoint(i + 1, self.seconds_trained)

                # Stop cleanly before the session runs out, to be resumed later
                if not finished and time.time() - session_start > max_seconds:
                    self.logger.info(f'Reached the time limit at batch {i + 1} of {n_batches}. '
                                     f'Run the same command with --resume to continue.')
                    return False

        self.logger.info(f'Best val PER: {self.best_val_PER:.4f}')
        self.logger.info(f'Total training time: {self.seconds_trained / 60:.1f} minutes')
        return True

    def record_validation(self, batch, train_loss, val_metrics, finished):
        ''' Log a validation step, keep the best model and update metrics.csv and results.json '''
        per, loss = val_metrics['avg_PER'], val_metrics['avg_loss']
        self.logger.info(f'Val batch {batch}: PER: {per:.4f} CTC loss: {loss:.4f} '
                         f'edit distance: {val_metrics["edit_distance"]} phonemes: {val_metrics["n_phonemes"]}')
        for true, pred in val_metrics['examples']:
            self.logger.info(f'  True: {true}')
            self.logger.info(f'  Pred: {pred}')

        # Keep the best model. If the PER is tied, the lower loss wins
        if (per, loss) < (self.best_val_PER, self.best_val_loss):
            self.best_val_PER, self.best_val_loss = per, loss
            self.best = {
                'batch' : batch,
                'PER' : per,
                'edit_distance' : val_metrics['edit_distance'],
                'n_phonemes' : val_metrics['n_phonemes'],
                'day_PER' : val_metrics['day_PER'],
            }
            self.save_best_model()

        metrics_path = os.path.join(self.args['output_dir'], 'metrics.csv')
        new_file = not os.path.exists(metrics_path)
        with open(metrics_path, 'a', newline='') as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(['batch', 'train_loss', 'val_loss', 'val_PER', 'learning_rate', 'hours'])
            writer.writerow([batch, f'{train_loss:.4f}', f'{loss:.4f}', f'{per:.4f}',
                             f'{self.learning_rate_scheduler.get_last_lr()[-1]:.6f}', f'{self.seconds_trained / 3600:.3f}'])

        with open(os.path.join(self.args['output_dir'], 'results.json'), 'w') as f:
            json.dump({
                'model' : self.args['model']['type'],
                'shared_day_layer' : self.args['model'].get('shared_day_layer', False),
                'parameters' : sum(p.numel() for p in self.model.parameters()),
                'finished' : finished,
                'batches_trained' : batch,
                'batch_size' : self.args['dataset']['batch_size'] * self.args.get('accumulation_steps', 1),
                'hours' : round(self.seconds_trained / 3600, 2),
                'final_PER' : per,
                'best' : self.best,
            }, f, indent=2)

    def benchmark(self, n):
        ''' Time n training batches and one validation pass without saving anything '''
        self.args['batches_per_val_step'] = 10 ** 9
        warmup = max(1, n // 5)
        self.model.train()
        for i, batch in enumerate(self.train_loader):
            if i == warmup:
                start = time.time()
            if i == n:
                break
            with torch.autocast(device_type = self.device.type, enabled = self.use_amp, dtype = self.amp_dtype):
                features, n_time_steps = self.transform_data(batch['input_features'].to(self.device), batch['n_time_steps'].to(self.device), 'train')
                logits, n_windows = self.run_model(features, n_time_steps, batch['day_indicies'])
            loss = self.ctc_loss(torch.permute(logits.float().log_softmax(2), [1, 0, 2]), batch['seq_class_ids'].to(self.device),
                                 n_windows, batch['phone_seq_lens'].to(self.device)).mean()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            loss.item()
        seconds_per_batch = (time.time() - start) / (n - warmup)
        start = time.time()
        self.validation(self.val_loader)
        result = {'model' : self.args['model']['type'], 'seconds_per_batch' : seconds_per_batch,
                  'seconds_per_validation' : time.time() - start}
        if self.device.type == 'cuda':
            result['peak_memory_gb'] = torch.cuda.max_memory_allocated() / 1e9
        with open(os.path.join(self.args['output_dir'], 'benchmark.json'), 'w') as f:
            json.dump(result, f, indent=2)
        self.logger.info(f'Benchmark: {result}')
        return result

    def validation(self, loader):
        '''
        Calculate the phoneme error rate (PER) and loss on the validation dataset
        '''
        self.model.eval()

        losses = []
        examples = []
        # [edit distance, number of phonemes] for each day
        days = {}

        for batch in loader:
            day = batch['day_indicies'][0].item()
            if self.args['dataset']['dataset_probability_val'][day] == 0:
                continue

            labels = batch['seq_class_ids']
            phone_seq_lens = batch['phone_seq_lens']

            with torch.no_grad():
                with torch.autocast(device_type = self.device.type, enabled = self.use_amp, dtype = self.amp_dtype):
                    features, n_time_steps = self.transform_data(batch['input_features'].to(self.device),
                                                                 batch['n_time_steps'].to(self.device), 'val')
                    logits, n_windows = self.run_model(features, n_time_steps, batch['day_indicies'])

                loss = self.ctc_loss(
                    torch.permute(logits.float().log_softmax(2), [1, 0, 2]),
                    labels.to(self.device),
                    n_windows,
                    phone_seq_lens.to(self.device),
                )
            losses += loss.tolist()

            best_paths = logits.argmax(dim=-1).cpu()
            for path, length, label, label_length in zip(best_paths, n_windows.tolist(), labels, phone_seq_lens.tolist()):
                # greedy CTC decoding: merge repeats, then drop blanks
                pred = [p for p in torch.unique_consecutive(path[:length]).tolist() if p != 0]
                true = label[:label_length].tolist()

                totals = days.setdefault(day, [0, 0])
                totals[0] += edit_distance(pred, true)
                totals[1] += len(true)
                if len(examples) < 2:
                    examples.append((' '.join(LOGIT_TO_PHONEME[p] for p in true), ' '.join(LOGIT_TO_PHONEME[p] for p in pred)))

        total_distance = sum(d for d, _ in days.values())
        total_phonemes = sum(n for _, n in days.values())
        return {
            'avg_PER' : total_distance / total_phonemes,
            'avg_loss' : float(np.mean(losses)),
            'edit_distance' : total_distance,
            'n_phonemes' : total_phonemes,
            'day_PER' : {self.args['dataset']['sessions'][d] : e / n for d, (e, n) in sorted(days.items())},
            'examples' : examples,
        }
