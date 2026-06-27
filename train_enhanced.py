import argparse
import os
import json
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold, StratifiedKFold
from ignite.engine import Engine, Events
from ignite.handlers import ModelCheckpoint, EarlyStopping
from ignite.handlers.tqdm_logger import ProgressBar
from ignite.metrics import Average
import time
import logging
import wandb
from pathlib import Path
import matplotlib.pyplot as plt
from torch.cuda.amp import GradScaler, autocast
import warnings
warnings.filterwarnings('ignore')

from datasets import get_custom_dataset
from model import Glow

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnhancedGlowTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() and config.get('cuda', True) else "cpu")
        self.best_models = []
        self.use_amp = config.get('mixed_precision', True) and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        
        # Memory optimization
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.cuda.empty_cache()
        
        logger.info(f"Device: {self.device}")
        logger.info(f"Mixed Precision: {self.use_amp}")
        
    def create_model(self, image_shape):
        """Create Glow model with current hyperparameters"""
        # Correct parameter order for Glow model
        model = Glow(
            image_shape,  # (H, W, C)
            self.config['hidden_channels'],
            self.config['K'],
            self.config['L'],
            self.config.get('actnorm_scale', 1.0),
            self.config.get('flow_permutation', 'invconv'),
            self.config.get('flow_coupling', 'additive'),
            self.config.get('LU_decomposed', False),
            1,  # num_classes
            self.config.get('learn_top', False),
            False  # y_condition
        )
        
        # Move to device and optimize
        model = model.to(self.device)
        
        # Compile model if PyTorch 2.0+
        if hasattr(torch, 'compile') and self.config.get('compile_model', False):
            try:
                model = torch.compile(model)
                logger.info("Model compiled with torch.compile")
            except:
                logger.warning("torch.compile failed, using regular model")
        
        return model
    
    def initialize_model(self, model, train_loader):
        """Properly initialize ActNorm layers"""
        logger.info("Initializing ActNorm layers...")
        model.train()
        
        # Use multiple batches for better initialization
        init_batches = []
        for i, (x, _) in enumerate(train_loader):
            if i >= 3:  # Use 3 batches
                break
            init_batches.append(x[:min(4, x.size(0))].to(self.device))
        
        with torch.no_grad():
            for batch in init_batches:
                try:
                    _ = model(batch, y_onehot=None)
                except Exception as e:
                    logger.warning(f"Initialization warning: {e}")
        
        logger.info("✅ ActNorm initialization completed")
        return model
    
    def compute_loss_with_regularization(self, model, x):
        """Enhanced loss computation with regularization"""
        try:
            if self.use_amp:
                with autocast():
                    z, nll, _ = model(x, y_onehot=None)
                    base_loss = torch.mean(nll)
            else:
                z, nll, _ = model(x, y_onehot=None)
                base_loss = torch.mean(nll)
            
            # Add regularization terms
            total_loss = base_loss
            
            # L2 regularization on weights
            if self.config.get('l2_reg', 0) > 0:
                l2_loss = 0
                for param in model.parameters():
                    l2_loss += torch.norm(param, 2)
                total_loss += self.config['l2_reg'] * l2_loss
            
            # Spectral normalization penalty (optional)
            if self.config.get('spectral_reg', 0) > 0:
                spectral_loss = 0
                for module in model.modules():
                    if hasattr(module, 'weight') and len(module.weight.shape) >= 2:
                        # Approximate spectral norm
                        w = module.weight.view(module.weight.size(0), -1)
                        spectral_loss += torch.norm(torch.mm(w, w.t()), 2)
                total_loss += self.config['spectral_reg'] * spectral_loss
            
            # Check for numerical issues
            if not torch.isfinite(total_loss):
                logger.warning(f"Non-finite loss: base={base_loss.item():.4f}")
                return torch.tensor(999.0, device=self.device)
            
            return total_loss, base_loss
            
        except Exception as e:
            logger.error(f"Loss computation error: {e}")
            return torch.tensor(999.0, device=self.device), torch.tensor(999.0, device=self.device)
    
    def create_optimizer(self, model):
        """Create optimizer with advanced settings"""
        params = []
        
        # Different learning rates for different parts
        flow_params = []
        other_params = []
        
        for name, param in model.named_parameters():
            if 'flow' in name:
                flow_params.append(param)
            else:
                other_params.append(param)
        
        if len(flow_params) > 0 and len(other_params) > 0:
            params = [
                {'params': flow_params, 'lr': self.config['lr']},
                {'params': other_params, 'lr': self.config['lr'] * 0.5}  # Lower LR for other parts
            ]
        else:
            params = model.parameters()
        
        if self.config.get('optimizer', 'adamw').lower() == 'adamw':
            optimizer = optim.AdamW(
                params,
                lr=self.config['lr'],
                weight_decay=self.config.get('weight_decay', 1e-5),
                betas=(self.config.get('beta1', 0.9), self.config.get('beta2', 0.999)),
                eps=1e-8
            )
        elif self.config.get('optimizer', 'adamw').lower() == 'lion':
            # Lion optimizer (if available)
            try:
                from lion_pytorch import Lion
                optimizer = Lion(
                    params,
                    lr=self.config['lr'] * 0.3,  # Lion typically needs lower LR
                    weight_decay=self.config.get('weight_decay', 1e-5)
                )
            except ImportError:
                logger.warning("Lion optimizer not available, using AdamW")
                optimizer = optim.AdamW(params, lr=self.config['lr'])
        else:
            optimizer = optim.Adamax(
                params,
                lr=self.config['lr'],
                weight_decay=self.config.get('weight_decay', 1e-5)
            )
        
        return optimizer
    
    def create_scheduler(self, optimizer):
        """Create learning rate scheduler"""
        scheduler_type = self.config.get('scheduler', 'plateau')
        
        if scheduler_type == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                mode='min', 
                factor=0.5, 
                patience=self.config.get('scheduler_patience', 10),
                verbose=True, 
                min_lr=1e-7,
                threshold=0.001
            )
        elif scheduler_type == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, 
                T_0=self.config.get('scheduler_t0', 20),
                T_mult=2,
                eta_min=1e-7
            )
        elif scheduler_type == 'exponential':
            scheduler = optim.lr_scheduler.ExponentialLR(
                optimizer,
                gamma=0.95
            )
        elif scheduler_type == 'onecycle':
            scheduler = optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.config['lr'],
                epochs=self.config['epochs'],
                steps_per_epoch=self.config.get('steps_per_epoch', 100)
            )
        else:
            scheduler = None
        
        return scheduler
    
    def train_fold(self, train_loader, val_loader, fold_idx=0):
        """Train a single fold with all enhancements"""
        logger.info(f"🚀 Starting fold {fold_idx + 1}")
        
        # Create model
        image_shape = (self.config['image_size'], self.config['image_size'], 3)
        model = self.create_model(image_shape)
        model = self.initialize_model(model, train_loader)
        
        # Create optimizer and scheduler
        optimizer = self.create_optimizer(model)
        scheduler = self.create_scheduler(optimizer)
        
        # Tracking variables
        best_val_loss = float('inf')
        train_losses = []
        val_losses = []
        learning_rates = []
        patience_counter = 0
        epoch_times = []
        
        # Wandb logging (optional)
        if self.config.get('use_wandb', False):
            wandb.init(
                project="glow-chameleon",
                name=f"fold_{fold_idx}",
                config=self.config,
                reinit=True
            )
        
        # Training step with mixed precision
        def train_step(engine, batch):
            model.train()
            x, _ = batch
            x = x.to(self.device, non_blocking=True)
            
            optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    total_loss, base_loss = self.compute_loss_with_regularization(model, x)
                
                if total_loss.item() < 999.0:
                    self.scaler.scale(total_loss).backward()
                    
                    # Gradient clipping
                    if self.config.get('max_grad_norm', 0) > 0:
                        self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 
                            self.config['max_grad_norm']
                        )
                    
                    self.scaler.step(optimizer)
                    self.scaler.update()
            else:
                total_loss, base_loss = self.compute_loss_with_regularization(model, x)
                
                if total_loss.item() < 999.0:
                    total_loss.backward()
                    
                    if self.config.get('max_grad_norm', 0) > 0:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 
                            self.config['max_grad_norm']
                        )
                    
                    optimizer.step()
            
            return {
                'loss': base_loss.item() if isinstance(base_loss, torch.Tensor) else base_loss,
                'total_loss': total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
            }
        
        # Validation step
        def val_step(engine, batch):
            model.eval()
            with torch.no_grad():
                x, _ = batch
                x = x.to(self.device, non_blocking=True)
                total_loss, base_loss = self.compute_loss_with_regularization(model, x)
                return {
                    'loss': base_loss.item() if isinstance(base_loss, torch.Tensor) else base_loss,
                    'total_loss': total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
                }
        
        # Create engines
        trainer = Engine(train_step)
        validator = Engine(val_step)
        
        # Attach metrics
        Average(output_transform=lambda x: x['loss']).attach(trainer, 'loss')
        Average(output_transform=lambda x: x['loss']).attach(validator, 'loss')
        
        # Progress bar
        ProgressBar(persist=True, desc=f"Fold {fold_idx+1}").attach(trainer, metric_names=['loss'])
        
        # Checkpointing
        fold_output_dir = os.path.join(self.config['output_dir'], f'fold_{fold_idx}')
        os.makedirs(fold_output_dir, exist_ok=True)
        
        checkpoint_handler = ModelCheckpoint(
            fold_output_dir, 'checkpoint', n_saved=2, require_empty=False
        )
        trainer.add_event_handler(Events.EPOCH_COMPLETED, checkpoint_handler, {'model': model})
        
        # Validation and logging with enhanced features
        @trainer.on(Events.EPOCH_COMPLETED)
        def validate_and_log(engine):
            nonlocal best_val_loss, patience_counter
            
            epoch_start = time.time()
            epoch = engine.state.epoch
            train_loss = engine.state.metrics['loss']
            
            # Run validation
            validator.run(val_loader)
            val_loss = validator.state.metrics['loss']
            
            # Track metrics
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            current_lr = optimizer.param_groups[0]['lr']
            learning_rates.append(current_lr)
            
            epoch_time = time.time() - epoch_start
            epoch_times.append(epoch_time)
            
            # Learning rate scheduling
            if scheduler:
                if self.config.get('scheduler') == 'plateau':
                    scheduler.step(val_loss)
                elif self.config.get('scheduler') == 'onecycle':
                    scheduler.step()
                else:
                    scheduler.step()
            
            # Enhanced logging
            logger.info(
                f"Fold {fold_idx+1}, Epoch {epoch:3d}: "
                f"Train={train_loss:.4f}, Val={val_loss:.4f}, "
                f"LR={current_lr:.2e}, Time={epoch_time:.1f}s"
            )
            
            # Wandb logging
            if self.config.get('use_wandb', False):
                wandb.log({
                    'fold': fold_idx,
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'learning_rate': current_lr,
                    'epoch_time': epoch_time
                })
            
            # Best model saving with detailed info
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                
                # Save comprehensive model state
                best_model_state = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler else None,
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'fold': fold_idx,
                    'config': self.config,
                    'train_losses': train_losses,
                    'val_losses': val_losses,
                    'learning_rates': learning_rates,
                    'scaler': self.scaler.state_dict() if self.scaler else None
                }
                
                torch.save(best_model_state, os.path.join(fold_output_dir, 'best_model.pth'))
                logger.info(f"💾 New best model saved! Val loss: {val_loss:.4f}")
                
                # Save model for inference
                inference_model = {
                    'model_state_dict': model.state_dict(),
                    'config': self.config,
                    'val_loss': val_loss,
                    'fold': fold_idx
                }
                torch.save(inference_model, os.path.join(fold_output_dir, 'inference_model.pth'))
            
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.config.get('early_stopping_patience', 20):
                logger.info(f"Early stopping at epoch {epoch} (patience: {patience_counter})")
                trainer.terminate()
            
            # Terminate on bad loss
            if train_loss > 50 or not np.isfinite(train_loss):
                logger.warning(f"Bad training loss ({train_loss:.2f}), terminating fold")
                trainer.terminate()
            
            # Memory cleanup
            if epoch % 10 == 0:
                torch.cuda.empty_cache()
        
        # Start training
        start_time = time.time()
        try:
            trainer.run(train_loader, max_epochs=self.config['epochs'])
            
            elapsed = time.time() - start_time
            avg_epoch_time = np.mean(epoch_times) if epoch_times else 0
            
            logger.info(f"✅ Fold {fold_idx+1} completed in {elapsed/60:.1f} minutes")
            logger.info(f"📊 Best validation loss: {best_val_loss:.4f}")
            logger.info(f"⏱️ Average epoch time: {avg_epoch_time:.1f}s")
            
            # Save training plots
            self.save_training_plots(fold_output_dir, train_losses, val_losses, learning_rates)
            
            return {
                'fold': fold_idx,
                'best_val_loss': best_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'learning_rates': learning_rates,
                'model_path': os.path.join(fold_output_dir, 'best_model.pth'),
                'inference_path': os.path.join(fold_output_dir, 'inference_model.pth'),
                'epochs_trained': len(train_losses),
                'total_time': elapsed,
                'avg_epoch_time': avg_epoch_time
            }
            
        except Exception as e:
            logger.error(f"❌ Fold {fold_idx+1} failed: {e}")
            return None
        
        finally:
            if self.config.get('use_wandb', False):
                wandb.finish()
    
    def save_training_plots(self, output_dir, train_losses, val_losses, learning_rates):
        """Save training visualization plots"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Loss curves
            epochs = range(1, len(train_losses) + 1)
            axes[0, 0].plot(epochs, train_losses, label='Training Loss', color='blue')
            axes[0, 0].plot(epochs, val_losses, label='Validation Loss', color='red')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('NLL Loss')
            axes[0, 0].set_title('Training and Validation Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Learning rate
            axes[0, 1].plot(epochs, learning_rates, color='green')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Learning Rate')
            axes[0, 1].set_title('Learning Rate Schedule')
            axes[0, 1].set_yscale('log')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Loss distribution
            axes[1, 0].hist(train_losses, bins=20, alpha=0.7, label='Train', color='blue')
            axes[1, 0].hist(val_losses, bins=20, alpha=0.7, label='Val', color='red')
            axes[1, 0].set_xlabel('Loss Value')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Loss Distribution')
            axes[1, 0].legend()
            
            # Overfitting analysis
            if len(train_losses) > 10:
                train_smooth = np.convolve(train_losses, np.ones(5)/5, mode='valid')
                val_smooth = np.convolve(val_losses, np.ones(5)/5, mode='valid')
                gap = val_smooth - train_smooth
                axes[1, 1].plot(range(len(gap)), gap, color='purple')
                axes[1, 1].set_xlabel('Epoch (smoothed)')
                axes[1, 1].set_ylabel('Val Loss - Train Loss')
                axes[1, 1].set_title('Overfitting Gap')
                axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'training_plots.png'), dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.warning(f"Could not save plots: {e}")
    
    def k_fold_train(self, dataset, k_folds=5):
        """Enhanced K-fold cross validation"""
        logger.info(f"🎯 Starting {k_folds}-fold cross validation")
        logger.info(f"📊 Total dataset size: {len(dataset)}")
        
        # Create K-fold splits
        kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        dataset_indices = list(range(len(dataset)))
        
        fold_results = []
        total_start_time = time.time()
        
        for fold_idx, (train_indices, val_indices) in enumerate(kfold.split(dataset_indices)):
            logger.info(f"📁 Fold {fold_idx+1}/{k_folds}: {len(train_indices)} train, {len(val_indices)} val")
            
            # Create train/val subsets
            train_subset = Subset(dataset, train_indices)
            val_subset = Subset(dataset, val_indices)
            
            # Create optimized data loaders
            train_loader = DataLoader(
                train_subset,
                batch_size=self.config['batch_size'],
                shuffle=True,
                num_workers=self.config.get('n_workers', 2),
                pin_memory=True if self.device.type == "cuda" else False,
                drop_last=True,
                persistent_workers=True if self.config.get('n_workers', 2) > 0 else False
            )
            
            val_loader = DataLoader(
                val_subset,
                batch_size=self.config.get('eval_batch_size', self.config['batch_size']),
                shuffle=False,
                num_workers=self.config.get('n_workers', 2),
                pin_memory=True if self.device.type == "cuda" else False,
                drop_last=False,
                persistent_workers=True if self.config.get('n_workers', 2) > 0 else False
            )
            
            # Update steps per epoch for scheduler
            self.config['steps_per_epoch'] = len(train_loader)
            
            # Train fold
            fold_result = self.train_fold(train_loader, val_loader, fold_idx)
            if fold_result:
                fold_results.append(fold_result)
                self.best_models.append(fold_result['inference_path'])
        
        # Comprehensive analysis
        if fold_results:
            self.analyze_kfold_results(fold_results, total_start_time)
        
        return fold_results
    
    def analyze_kfold_results(self, fold_results, total_start_time):
        """Comprehensive analysis of K-fold results"""
        val_losses = [r['best_val_loss'] for r in fold_results]
        train_times = [r['total_time'] for r in fold_results]
        
        # Statistics
        mean_val_loss = np.mean(val_losses)
        std_val_loss = np.std(val_losses)
        best_fold_idx = np.argmin(val_losses)
        worst_fold_idx = np.argmax(val_losses)
        
        total_time = time.time() - total_start_time
        
        # Detailed logging
        logger.info("🎉 K-FOLD CROSS VALIDATION RESULTS:")
        logger.info("=" * 50)
        logger.info(f"📊 Validation Loss Statistics:")
        logger.info(f"   Mean: {mean_val_loss:.4f} ± {std_val_loss:.4f}")
        logger.info(f"   Best:  {np.min(val_losses):.4f} (Fold {best_fold_idx + 1})")
        logger.info(f"   Worst: {np.max(val_losses):.4f} (Fold {worst_fold_idx + 1})")
        logger.info(f"   Range: {np.max(val_losses) - np.min(val_losses):.4f}")
        logger.info(f"   CV:    {std_val_loss/mean_val_loss:.3f}")
        
        logger.info(f"⏱️ Time Statistics:")
        logger.info(f"   Total time: {total_time/3600:.2f} hours")
        logger.info(f"   Avg fold time: {np.mean(train_times)/60:.1f} minutes")
        logger.info(f"   Fastest fold: {np.min(train_times)/60:.1f} minutes")
        logger.info(f"   Slowest fold: {np.max(train_times)/60:.1f} minutes")
        
        # Model quality assessment
        if mean_val_loss < 5.0:
            logger.info("✅ EXCELLENT: Model quality is excellent (NLL < 5)")
        elif mean_val_loss < 10.0:
            logger.info("🟡 GOOD: Model quality is good (5 ≤ NLL < 10)")
        else:
            logger.info("🔴 POOR: Model needs improvement (NLL ≥ 10)")
        
        # Save comprehensive results
        results_summary = {
            'k_folds': len(fold_results),
            'fold_results': fold_results,
            'statistics': {
                'mean_val_loss': float(mean_val_loss),
                'std_val_loss': float(std_val_loss),
                'min_val_loss': float(np.min(val_losses)),
                'max_val_loss': float(np.max(val_losses)),
                'cv_score': float(std_val_loss/mean_val_loss),
                'best_fold': int(best_fold_idx),
                'worst_fold': int(worst_fold_idx)
            },
            'timing': {
                'total_time_hours': float(total_time/3600),
                'avg_fold_time_minutes': float(np.mean(train_times)/60),
                'total_epochs': sum(r['epochs_trained'] for r in fold_results)
            },
            'config': self.config,
            'model_paths': self.best_models
        }
        
        # Save results
        with open(os.path.join(self.config['output_dir'], 'kfold_results.json'), 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        # Create ensemble model info
        ensemble_info = {
            'best_models': self.best_models,
            'weights': [1.0/len(self.best_models)] * len(self.best_models),  # Equal weights
            'mean_val_loss': float(mean_val_loss),
            'config': self.config
        }
        
        with open(os.path.join(self.config['output_dir'], 'ensemble_info.json'), 'w') as f:
            json.dump(ensemble_info, f, indent=2)
        
        logger.info(f"📁 Results saved to: {self.config['output_dir']}")
        logger.info("=" * 50)

def hyperparameter_search(base_config, param_grid, dataset):
    """Simple grid search for hyperparameters"""
    logger.info("Starting hyperparameter search")
    
    best_score = float('inf')
    best_params = None
    all_results = []
    
    # Generate all parameter combinations
    import itertools
    keys = param_grid.keys()
    values = param_grid.values()
    
    for combination in itertools.product(*values):
        params = dict(zip(keys, combination))
        
        # Update config with new parameters
        current_config = base_config.copy()
        current_config.update(params)
        
        logger.info(f"Testing parameters: {params}")
        
        # Create trainer
        trainer = ModelTrainer(current_config)
        
        # Train with single fold for speed
        image_shape, num_classes, train_dataset, val_dataset = get_custom_dataset(
            augment=current_config['augment'],
            dataroot=current_config['dataroot'],
            image_size=current_config['image_size']
        )
        
        # Combine datasets for hyperparameter search
        full_dataset = torch.utils.data.ConcatDataset([train_dataset, val_dataset])
        
        # Quick 2-fold validation
        try:
            fold_results = trainer.k_fold_train(full_dataset, k_folds=2)
            if fold_results:
                avg_loss = np.mean([r['best_val_loss'] for r in fold_results])
                
                result = {
                    'params': params,
                    'avg_val_loss': avg_loss,
                    'fold_results': fold_results
                }
                all_results.append(result)
                
                if avg_loss < best_score:
                    best_score = avg_loss
                    best_params = params
                    
                logger.info(f"Average validation loss: {avg_loss:.4f}")
            
        except Exception as e:
            logger.error(f"Hyperparameter combination failed: {e}")
    
    logger.info(f"Best hyperparameters: {best_params}")
    logger.info(f"Best validation loss: {best_score:.4f}")
    
    return best_params, all_results

def main():
    parser = argparse.ArgumentParser(description="Production Glow Training")
    
    # Dataset parameters
    parser.add_argument("--dataroot", type=str, default=".")
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--augment", action="store_true")
    
    # Training parameters
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    
    # Model parameters
    parser.add_argument("--hidden_channels", type=int, default=128)
    parser.add_argument("--K", type=int, default=12)
    parser.add_argument("--L", type=int, default=3)
    
    # Advanced training options
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adamax", "lion"])
    parser.add_argument("--scheduler", type=str, default="plateau", choices=["plateau", "cosine", "exponential", "onecycle"])
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--early_stopping_patience", type=int, default=20)
    parser.add_argument("--mixed_precision", action="store_true", default=True)
    parser.add_argument("--compile_model", action="store_true")
    
    # Regularization
    parser.add_argument("--l2_reg", type=float, default=0.0)
    parser.add_argument("--spectral_reg", type=float, default=0.0)
    
    # Cross validation
    parser.add_argument("--k_folds", type=int, default=5)
    
    # Logging and tracking
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="glow-chameleon")
    
    # System parameters
    parser.add_argument("--n_workers", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default="output_production")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup wandb if requested
    if args.use_wandb:
        wandb.login()
    
    # Load dataset
    logger.info("📂 Loading dataset...")
    image_shape, num_classes, train_dataset, val_dataset = get_custom_dataset(
        augment=args.augment,
        dataroot=args.dataroot,
        image_size=args.image_size
    )
    
    # Combine datasets for K-fold
    full_dataset = torch.utils.data.ConcatDataset([train_dataset, val_dataset])
    logger.info(f"📊 Total dataset size: {len(full_dataset)}")
    
    # Configuration
    config = vars(args)
    
    # Create trainer and start training
    logger.info("🚀 Starting production training...")
    trainer = EnhancedGlowTrainer(config)
    fold_results = trainer.k_fold_train(full_dataset, k_folds=args.k_folds)
    
    # Save final configuration
    with open(os.path.join(args.output_dir, 'final_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    logger.info("🎉 Training completed successfully!")

if __name__ == "__main__":
    main()