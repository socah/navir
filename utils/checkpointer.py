import os
import logging
import shutil
# import configs.glob_cfg as glob_cfg

from tf_keras.src.callbacks import Callback

class CustomCheckpointer(Callback):
    """Class to save model checkpoints based on different saving modes
    
    Usage:
        1) Initialize the checkpointer before the training loop.
        2) save_checkpoint() on each training step.
    """

    # def __init__(self, model_kwargs, saving_modes, ckpt_dir='checkpoints/', meta=None):
    # """Args:
    #         model_kwargs (dict): Dictionary containing GeneralNeuralNet model kwargs. Used to initialize the model.
    #         saving_modes (list): List of strings containing the saving modes. Available modes:
    #             - 'last n': Save last n checkpoints.
    #             - 'best k': Save top k checkpoints based on validation score.
    #             - 'every n': Save checkpoint every n epochs.
    #         ckpt_dir (str): Directory to save the checkpoints.
    #         meta (dict): Dictionary containing additional information to save in the checkpoint.      
    #     """
    def __init__(self, monitor, saving_modes, weights_only=False, ckpt_dir='checkpoints/', obj_direction='min'):
        super().__init__()
        self.saving_modes = saving_modes
        self.ckpt_dir = ckpt_dir
        self.monitor = monitor
        self.save_weights_only = weights_only
        assert obj_direction in ['min', 'max'], "obj_direction must be 'min' or 'max'"
        self.obj_direction = obj_direction
        if self.save_weights_only:
            self.suffix = ".weights.h5"
        else:
            self.suffix = ".keras"
        self.options = None
        # self.model_kwargs = model_kwargs
        # self.meta = meta

        try:
            os.mkdir(ckpt_dir)
            logging.info('Created checkpoint directory.')
        except OSError:
            print('Checkpoint directory already exists.')
    
        for saving_mode in saving_modes:
            if saving_mode.split(' ')[0] == 'last':
                self.n_last_epochs = int(saving_mode.split(' ')[1])
            if saving_mode.split(' ')[0] == 'best':
                self.topk = int(saving_mode.split(' ')[1])
            if saving_mode.split(' ')[0] == 'every':
                self.every_n_epochs = int(saving_mode.split(' ')[1])

    def on_epoch_end(self, epoch, logs=None):
        """Check if the checkpoint should be saved based on the saving modes and save accordingly.
        Args:
            model: Model to save.
            optimizer: Optimizer to save.
            scheduler: Scheduler to save.
            epoch: Current epoch.
            step: Current training step.
            monitor_val: Validation score, according to which the best checkpoints are saved.
        """
        monitor_val = logs.get(self.monitor)
        ckpt_args = {
            'model': self.model,
            'epoch': epoch,
            'monitor_val': monitor_val,
            # 'meta': self.meta
        }

        if hasattr(self, 'topk'):
            self.save_topk_checkpoints(**ckpt_args)

        if hasattr(self, 'every_n_epochs'):
            self.save_every_n_checkpoints(**ckpt_args)
        
        if hasattr(self, 'n_last_epochs'):
            self.save_last_n_checkpoints(**ckpt_args)
    
    def save_ckpt(self, ckpt_args, ckpt_name):
        dirpath = os.path.join(self.ckpt_dir, ckpt_name)
        os.makedirs(dirpath, exist_ok=True)
        filepath = os.path.join(dirpath, 'model' + self.suffix)
        if self.save_weights_only:
            self.model.save_weights(
                filepath,
                overwrite=True,
                options=self.options,
            )
        else:
            self.model.save(
                filepath,
                overwrite=True,
                #options=self.options,
            )

        # save quantized models if applicable
        if hasattr(self.model, '_has_quantized_models') and self.model._has_quantized_models:
            if self.model.has_image_enc:
                self.model.image_encoder_q.save(os.path.join(dirpath, 'image_encoder_q.keras'))
            if self.model.has_spec_enc:
                self.model.spec_encoder_q.save(os.path.join(dirpath, 'spec_encoder_q.keras'))
            if hasattr(self.model, 'has_video_enc_cnn') and self.model.has_video_enc_cnn:
                self.model.video_encoder_q.save(os.path.join(dirpath, 'video_encoder_q.keras'))
            self.model.predictor_q.save(os.path.join(dirpath, 'predictor_q.keras'))

        logging.info(f'Checkpoint {ckpt_name} saved!')

    def save_topk_checkpoints(self, **ckpt_args):
        # list existing topk checkpoints. Checkpoints name: best_epoch_{epoch}_score_{monitor_val}{self.suffix}
        file_list = os.listdir(self.ckpt_dir)
        topk_ckpts = []
        for file in file_list:
            if file.startswith('best_epoch'):
                topk_ckpts.append(file)
        # topk_ckpts_scores = [float(ckpt.split('_')[-1].split(self.suffix)[0]) for ckpt in topk_ckpts]
        topk_ckpts_scores = [float(ckpt.split('_')[-1]) for ckpt in topk_ckpts]
        ckpt_name = f"best_epoch_{ckpt_args['epoch']}_score_{ckpt_args['monitor_val']}"#{self.suffix}"
        if len(topk_ckpts_scores) >= self.topk:
            if self.obj_direction == 'max':
                min_score = min(topk_ckpts_scores)
                # if monitor_val is greater than min_score, remove the checkpoint with min_score
                if ckpt_args['monitor_val'] > min_score:
                    self.save_ckpt(ckpt_args, ckpt_name)
                    # os.remove(os.path.join(self.ckpt_dir, topk_ckpts[topk_ckpts_scores.index(min_score)]))
                    shutil.rmtree(os.path.join(self.ckpt_dir, topk_ckpts[topk_ckpts_scores.index(min_score)]))
            else:
                max_score = max(topk_ckpts_scores)
                # if monitor_val is less than max_score, remove the checkpoint with max_score
                if ckpt_args['monitor_val'] < max_score:
                    self.save_ckpt(ckpt_args, ckpt_name)
                    # os.remove(os.path.join(self.ckpt_dir, topk_ckpts[topk_ckpts_scores.index(max_score)]))
                    shutil.rmtree(os.path.join(self.ckpt_dir, topk_ckpts[topk_ckpts_scores.index(max_score)]))
        else:
            self.save_ckpt(ckpt_args, ckpt_name)

    def save_every_n_checkpoints(self, **ckpt_args):
        if ckpt_args['epoch'] % self.every_n_epochs == 0:
            ckpt_name = f"periodic_epoch_{ckpt_args['epoch']}_score_{ckpt_args['monitor_val']}"#{self.suffix}"
            # torch.save(ckpt_args, os.path.join(self.ckpt_dir, ckpt_name))
            self.save_ckpt(ckpt_args, ckpt_name)
            logging.info(f'Checkpoint {ckpt_name} saved!')
    
    def save_last_n_checkpoints(self, **ckpt_args):
        ckpt_name = f"last_epoch_{ckpt_args['epoch']}_score_{ckpt_args['monitor_val']}"#{self.suffix}"
        self.save_ckpt(ckpt_args, ckpt_name)
        
        file_list = os.listdir(self.ckpt_dir)
        last_ckpts = []
        for file in file_list:
            if file.startswith('last_epoch'):
                last_ckpts.append(file)
        last_ckpts_epochs = [int(ckpt.split('_')[2]) for ckpt in last_ckpts]
        
        while len(last_ckpts) > self.n_last_epochs:
            # find smallest epoch
            min_epoch = min(last_ckpts_epochs)
            # remove the checkpoint with min_epoch
            # os.remove(os.path.join(self.ckpt_dir, last_ckpts[last_ckpts_epochs.index(min_epoch)]))
            shutil.rmtree(os.path.join(self.ckpt_dir, last_ckpts[last_ckpts_epochs.index(min_epoch)]))
            last_ckpts.remove(last_ckpts[last_ckpts_epochs.index(min_epoch)])
            last_ckpts_epochs.remove(min_epoch)
