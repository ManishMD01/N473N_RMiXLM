#!/usr/bin/env python3
"""
Training Script for Vocal-to-Remix MusicGen Fine-tuning

Fine-tunes MusicGen Melody model conditioned on vocal audio
using LoRA for memory-efficient training on consumer GPUs.
"""

import os
import yaml
import argparse
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from importlib import import_module

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from audiocraft.models import MusicGen
from audiocraft.models.loaders import load_compression_model
from audiocraft.modules.conditioners import ConditioningAttributes

_dataset_loader = import_module("2_dataset_loader")
VocalRemixDataset = _dataset_loader.VocalRemixDataset
MusicGenCollator = _dataset_loader.MusicGenCollator
create_dataloaders = _dataset_loader.create_dataloaders


@dataclass
class TrainingState:
    epoch: int = 0
    step: int = 0
    best_val_loss: float = float('inf')


def setup_logging(log_dir: Path):
    """Setup logging configuration."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def apply_lora(model: nn.Module, config: Dict) -> nn.Module:
    """Apply LoRA adapters to the model."""
    try:
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        raise RuntimeError("PEFT not installed. Run: pip install peft")
    
    lora_config = LoraConfig(
        r=config['lora_rank'],
        lora_alpha=config['lora_alpha'],
        lora_dropout=config['lora_dropout'],
        target_modules=config['lora_target_modules'],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def load_model(config: Dict, device: str) -> MusicGen:
    """Load pretrained MusicGen Melody model."""
    logger = logging.getLogger(__name__)
    
    logger.info(f"Loading model: {config['model_name']}")
    if device == 'cpu':
        from audiocraft.modules import transformer as transformer_module
        transformer_module.set_efficient_attention_backend('torch')
        transformer_module._verify_xformers_memory_efficient_compat = lambda: None

    model = MusicGen.get_pretrained(config['model_name'], device=device)
    
    model.lm.eval()
    model.compression_model.eval()
    
    for param in model.compression_model.parameters():
        param.requires_grad = False
    
    if config['use_lora']:
        logger.info("Applying LoRA adapters...")
        model.lm = apply_lora(model.lm, config)
        model.lm.train()
    else:
        for param in model.lm.parameters():
            param.requires_grad = True
        model.lm.train()
    
    return model


def compute_loss(
    model: MusicGen,
    batch: Dict,
    device: str,
) -> Tuple[torch.Tensor, Dict]:
    """
    Compute training loss for vocal-conditioned generation.
    
    The loss is cross-entropy between predicted and target EnCodec tokens.
    """
    remix_codes = batch['remix_codes']  # [B, K, T]
    vocal_codes = batch['vocal_codes']  # [B, K, T]
    text_tokens = batch['text_tokens']  # [B, L]
    
    B, K, T = remix_codes.shape
    
    conditions = []
    for b in range(B):
        attrs = ConditioningAttributes(
            text={},
            wav=vocal_codes[b:b+1].to(device)
        )
        conditions.append(attrs)
    
    with autocast(enabled=True):
        lm_output = model.lm.compute_predictions(
            codes=remix_codes.to(device),
            conditions=conditions,
        )
    
    logits = lm_output.logits  # [B, T, K, vocab_size]
    targets = remix_codes.to(device)  # [B, K, T]
    
    logits = logits.permute(0, 2, 1, 3).contiguous()  # [B, K, T, vocab_size]
    targets = targets.contiguous()  # [B, K, T]
    
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-1,
    )
    
    metrics = {
        'loss': loss.item(),
        'perplexity': torch.exp(loss).item(),
    }
    
    return loss, metrics


def validate(
    model: MusicGen,
    val_loader: DataLoader,
    config: Dict,
    device: str,
) -> Dict:
    """Run validation loop."""
    model.lm.eval()
    total_loss = 0.0
    total_steps = 0
    metrics_sum = {'loss': 0.0, 'perplexity': 0.0}
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation", leave=False):
            loss, metrics = compute_loss(model, batch, device)
            total_loss += loss.item()
            total_steps += 1
            for k, v in metrics.items():
                metrics_sum[k] += v
    
    avg_metrics = {k: v / total_steps for k, v in metrics_sum.items()}
    model.lm.train()
    
    return avg_metrics


def save_checkpoint(
    model: MusicGen,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    state: TrainingState,
    config: Dict,
    path: Path,
    is_best: bool = False,
):
    """Save training checkpoint."""
    checkpoint_dir = Path(config['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    if config['use_lora']:
        model_state = model.lm.state_dict()
    else:
        model_state = model.lm.state_dict()
    
    checkpoint = {
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'scaler_state_dict': scaler.state_dict(),
        'epoch': state.epoch,
        'step': state.step,
        'best_val_loss': state.best_val_loss,
        'config': config,
    }
    
    torch.save(checkpoint, path)
    
    if is_best:
        best_path = checkpoint_dir / 'best_model.pt'
        torch.save(checkpoint, best_path)
    
    checkpoints = sorted(checkpoint_dir.glob('checkpoint_epoch_*.pt'))
    while len(checkpoints) >= config['max_checkpoints']:
        checkpoints[0].unlink()
        checkpoints = sorted(checkpoint_dir.glob('checkpoint_epoch_*.pt'))


def load_checkpoint(
    model: MusicGen,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    path: Path,
    config: Dict,
) -> TrainingState:
    """Load training checkpoint."""
    checkpoint = torch.load(path, map_location='cpu')
    
    if config['use_lora']:
        model.lm.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.lm.load_state_dict(checkpoint['model_state_dict'])
    
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    scaler.load_state_dict(checkpoint['scaler_state_dict'])
    
    state = TrainingState(
        epoch=checkpoint['epoch'],
        step=checkpoint['step'],
        best_val_loss=checkpoint['best_val_loss'],
    )
    
    return state


def train(config: Dict, resume_from: Optional[str] = None):
    """Main training loop."""
    logger = setup_logging(Path(config['checkpoint_dir']))
    device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    
    logger.info(f"Using device: {device}")
    logger.info(f"Config: {config}")
    
    model = load_model(config, device)
    model.to(device)
    
    train_dataset = VocalRemixDataset(
        manifest_path=config['train_manifest'],
        sample_rate=config['sample_rate'],
        segment_duration=config['chunk_duration'],
        random_crop=True,
        augment=True,
    )
    
    val_dataset = VocalRemixDataset(
        manifest_path=config['val_manifest'],
        sample_rate=config['sample_rate'],
        segment_duration=config['chunk_duration'],
        random_crop=False,
        augment=False,
    )
    
    collator = MusicGenCollator(model, device=device)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        prefetch_factor=config['prefetch_factor'],
        collate_fn=collator,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        prefetch_factor=config['prefetch_factor'],
        collate_fn=collator,
        drop_last=False,
    )
    
    trainable_params = [p for p in model.lm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.95),
    )
    
    num_training_steps = len(train_loader) * config['num_epochs']
    num_warmup_steps = config['warmup_steps']
    
    def lr_lambda(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - step) / float(max(1, num_training_steps - num_warmup_steps))
        )
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    scaler = GradScaler(enabled=(config['mixed_precision'] != 'no'))
    
    state = TrainingState()
    
    if resume_from:
        logger.info(f"Resuming from {resume_from}")
        state = load_checkpoint(model, optimizer, scheduler, scaler, Path(resume_from), config)
        logger.info(f"Resumed at epoch {state.epoch}, step {state.step}")
    
    logger.info("Starting training...")
    
    for epoch in range(state.epoch, config['num_epochs']):
        state.epoch = epoch
        model.lm.train()
        
        epoch_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['num_epochs']}")
        
        for step, batch in enumerate(progress_bar):
            state.step += 1
            
            optimizer.zero_grad()
            
            with autocast(enabled=(config['mixed_precision'] != 'no')):
                loss, metrics = compute_loss(model, batch, device)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, config['max_grad_norm'])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            epoch_loss += loss.item()
            
            if state.step % config['log_interval'] == 0:
                lr = optimizer.param_groups[0]['lr']
                progress_bar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'ppl': f"{metrics['perplexity']:.2f}",
                    'lr': f"{lr:.2e}"
                })
                logger.info(
                    f"Step {state.step} | Loss: {loss.item():.4f} | "
                    f"PPL: {metrics['perplexity']:.2f} | LR: {lr:.2e}"
                )
        
        avg_train_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.4f}")
        
        val_metrics = validate(model, val_loader, config, device)
        logger.info(f"Epoch {epoch+1} Val Loss: {val_metrics['loss']:.4f} | "
                    f"Val PPL: {val_metrics['perplexity']:.2f}")
        
        is_best = val_metrics['loss'] < state.best_val_loss
        if is_best:
            state.best_val_loss = val_metrics['loss']
        
        if (epoch + 1) % config['save_every_n_epochs'] == 0:
            ckpt_path = Path(config['checkpoint_dir']) / f'checkpoint_epoch_{epoch+1}.pt'
            save_checkpoint(model, optimizer, scheduler, scaler, state, config, ckpt_path, is_best)
            logger.info(f"Saved checkpoint to {ckpt_path}")
    
    final_path = Path(config['checkpoint_dir']) / 'final_model.pt'
    save_checkpoint(model, optimizer, scheduler, scaler, state, config, final_path, True)
    logger.info(f"Training complete. Final model saved to {final_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Vocal-to-Remix MusicGen")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default=None, help="Override device")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    if args.device:
        config['device'] = args.device
    else:
        config['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    train(config, resume_from=args.resume)


if __name__ == "__main__":
    main()