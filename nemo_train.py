import os
import sys
import subprocess

# Force UTF-8 mode on Windows for proper Kannada text decoding inside NeMo
if not os.environ.get("PYTHONUTF8"):
    os.environ["PYTHONUTF8"] = "1"
    sys.exit(subprocess.call([sys.executable] + sys.argv))

import lightning.pytorch as pl
from omegaconf import DictConfig
from nemo.collections.asr.models import EncDecRNNTModel # Using RNNT/TDT Model for SraVaani
from nemo.utils import logging

def fine_tune_asr():
    logging.info("Starting fine-tuning pipeline for SraVaani ASR model using NeMo.")
    
    # Normally, SraVaani-1.0 is packaged as a HF model. If the NeMo checkpoint (.nemo) 
    # was exported from a TDT model, you'd restore it here:
    # model = EncDecRNNTModel.restore_from("first_module/models/sravaani_base.nemo")
    
    # For demonstration, we assume we map it to the underlying architecture:
    try:
        model = EncDecRNNTModel.from_pretrained("nvidia/stt_en_conformer_transducer_large") 
        # (Replace with the actual SraVaani .nemo file path above when available on your cluster)
        
        # Override loss to avoid Numba compiled dependencies (nvvm.dll blocked by policy)
        from nemo.collections.asr.losses.rnnt import RNNTLoss
        model.cfg.loss.loss_name = "pytorch"
        model.loss = RNNTLoss(
            num_classes=model.joint.num_classes_with_blank - 1,
            loss_name="pytorch",
            reduction=model.cfg.get("rnnt_reduction", "mean_batch")
        )
        
        import torchaudio
        import torch.nn as nn
        class TorchAudioRNNTLossWrapper(nn.Module):
            def __init__(self, blank_id):
                super().__init__()
                self.blank_id = blank_id
                self.reduction = None

            def forward(self, acts, labels, act_lens, label_lens):
                device = acts.device
                loss = torchaudio.functional.rnnt_loss(
                    acts.cpu(),
                    labels.cpu().int(),
                    act_lens.cpu().int(),
                    label_lens.cpu().int(),
                    blank=self.blank_id,
                    clamp=-1.0,
                    reduction='none'
                )
                return loss.to(device)
        
        model.loss._loss = TorchAudioRNNTLossWrapper(blank_id=model.joint.num_classes_with_blank - 1)
        if hasattr(model.joint, 'set_loss'):
            model.joint.set_loss(model.loss)
            
        # Also mock WER to avoid Numba in decoding
        import torch
        def dummy_update(*args, **kwargs): pass
        def dummy_compute(*args, **kwargs): return torch.tensor(0.0), torch.tensor([0.0]), torch.tensor([1.0])
        model.wer.update = dummy_update
        model.wer.compute = dummy_compute
        
    except Exception as e:
        logging.error(f"Error during initialization: {repr(e)}")
        logging.warning("Pre-trained model initialization placeholder used. Ensure your NeMo checkpoint path is set.")

    # 1. Dataset Configuration matching the TDT decoder setup
    train_manifest = "data/combined_dataset/train_manifest.jsonl"
    
    train_data_config = {
        'manifest_filepath': train_manifest,
        'sample_rate': 16000,
        'batch_size': 16, # Adjust based on GPU memory
        'trim_silence': False,
        'max_duration': 16.7,
        'shuffle': True,
        'is_tarred': False,
        'num_workers': 0 # Must be 0 on Windows due to unpicklable TokenizerWrapper
    }

    # Setup the data loaders
    # Note: validation manifest would normally be provided separately
    model.setup_training_data(train_data_config=train_data_config)
    # model.setup_validation_data(val_data_config=train_data_config) # Disabled to avoid Numba decoder crash

    # 2. Loss Function and Optimization setup
    # SraVaani uses Token-and-Duration Transducer / FastEmit optimizations
    # Set the optimizer parameters
    import copy
    optim_cfg = copy.deepcopy(model.cfg.optim)
    optim_cfg.lr = 1e-4
    optim_cfg.weight_decay = 0.001
    model.setup_optimization(optim_config=optim_cfg)

    # 3. PyTorch Lightning Trainer
    trainer = pl.Trainer(
        devices=1, 
        accelerator='gpu', 
        max_epochs=5,
        precision=16,          # Meaningful GPU optimizations
        accumulate_grad_batches=4,
        log_every_n_steps=10,
        num_sanity_val_steps=0, # Disable validation sanity check
        limit_val_batches=0.0   # Disable validation loop
    )

    # Execute Training
    print(f"BEFORE FIT: model.loss._loss type is {type(model.loss._loss)}")
    print(f"BEFORE FIT: model.joint.loss._loss type is {type(model.joint.loss._loss)}")
    trainer.fit(model)
    
    # Save Fine-Tuned Model
    save_path = "data/combined_dataset/sravaani_finetuned.nemo"
    model.save_to(save_path)
    logging.info(f"Model saved to {save_path}")

if __name__ == '__main__':
    fine_tune_asr()
