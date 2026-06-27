import argparse
import os
import json
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from ignite.engine import Engine, Events
from ignite.handlers import ModelCheckpoint
from ignite.handlers.tqdm_logger import ProgressBar

from datasets import get_custom_dataset
from model import Glow


def check_dataset(dataset, dataroot, augment, image_size):
    if dataset == "custom":
        return get_custom_dataset(augment, dataroot, image_size)
    else:
        raise ValueError(f"Only 'custom' dataset supported. Got: {dataset}")


def main(
    dataset,
    dataroot,
    download,
    augment,
    batch_size,
    eval_batch_size,
    epochs,
    saved_model,
    seed,
    hidden_channels,
    K,
    L,
    actnorm_scale,
    flow_permutation,
    flow_coupling,
    LU_decomposed,
    learn_top,
    y_condition,
    y_weight,
    max_grad_clip,
    max_grad_norm,
    lr,
    n_workers,
    cuda,
    n_init_batches,
    output_dir,
    saved_optimizer,
    warmup,
    image_size,
):

    device = "cpu" if (not torch.cuda.is_available() or not cuda) else "cuda:0"

    print(f"Using device: {device}")
    print(f"Training on {dataset} dataset")

    # Get dataset
    image_shape, num_classes, train_dataset, test_dataset = check_dataset(
        dataset, dataroot, augment, image_size
    )

    # Data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=n_workers,
        drop_last=True
    )

    test_loader = DataLoader(
        test_dataset, 
        batch_size=eval_batch_size, 
        shuffle=False, 
        num_workers=n_workers,
        drop_last=False
    )

    # Model
    model = Glow(
        image_shape, hidden_channels, K, L, actnorm_scale,
        flow_permutation, flow_coupling, LU_decomposed, num_classes,
        learn_top, y_condition
    )

    model = model.to(device)

    # Memory optimization
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # Optimizer
    optimizer = optim.Adamax(model.parameters(), lr=lr, weight_decay=5e-5)

    # Loss function
    def compute_loss(model, x, y):
        if y_condition:
            y_onehot = torch.zeros_like(y).float()
            y_onehot.scatter_(1, y.view(-1, 1), 1)
        else:
            y_onehot = None

        z, nll, y_logits = model(x, y_onehot)
        losses = {}
        losses["nll"] = torch.mean(nll)

        if y_condition:
            losses["y_logits"] = torch.nn.functional.cross_entropy(y_logits, y.long())
            losses["total_loss"] = losses["nll"] + y_weight * losses["y_logits"]
        else:
            losses["total_loss"] = losses["nll"]

        return losses

    # Training step function
    def train_step(engine, batch):
        model.train()
        x, y = batch
        x = x.to(device)
        y = y.to(device)

        losses = compute_loss(model, x, y)

        optimizer.zero_grad()
        losses["total_loss"].backward()

        if max_grad_clip > 0:
            torch.nn.utils.clip_grad_value_(model.parameters(), max_grad_clip)
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()

        return {
            'loss': losses["total_loss"].item(),
            'nll': losses["nll"].item()
        }

    # Validation step function
    def validation_step(engine, batch):
        model.eval()
        with torch.no_grad():
            x, y = batch
            x = x.to(device)
            y = y.to(device)
            
            losses = compute_loss(model, x, y)
            
            return {
                'loss': losses["total_loss"].item(),
                'nll': losses["nll"].item()
            }

    # Create engines
    trainer = Engine(train_step)
    evaluator = Engine(validation_step)

    # Progress bar
    ProgressBar(persist=True).attach(trainer, metric_names=['loss', 'nll'])

    # Checkpointing
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_handler = ModelCheckpoint(
        output_dir, "glow", n_saved=5, require_empty=False
    )
    
    trainer.add_event_handler(
        Events.EPOCH_COMPLETED, checkpoint_handler, {"model": model}
    )

    # Validation at end of each epoch
    @trainer.on(Events.EPOCH_COMPLETED)
    def validate(engine):
        evaluator.run(test_loader)
        val_metrics = evaluator.state.metrics
        
        # Calculate average validation loss
        val_losses = []
        for batch in test_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)
            
            model.eval()
            with torch.no_grad():
                losses = compute_loss(model, x, y)
                val_losses.append(losses["total_loss"].item())
        
        avg_val_loss = sum(val_losses) / len(val_losses)
        print(f"Epoch {engine.state.epoch}: Train Loss = {engine.state.output['loss']:.4f}, "
              f"Validation NLL = {avg_val_loss:.4f}")

    # Save hyperparameters
    hparams = {
        'dataset': dataset,
        'image_size': image_size,
        'batch_size': batch_size,
        'hidden_channels': hidden_channels,
        'K': K,
        'L': L,
        'actnorm_scale': actnorm_scale,
        'flow_permutation': flow_permutation,
        'flow_coupling': flow_coupling,
        'LU_decomposed': LU_decomposed,
        'learn_top': learn_top,
        'y_condition': y_condition,
        'augment': augment,
        'dataroot': dataroot
    }

    with open(os.path.join(output_dir, 'hparams.json'), 'w') as f:
        json.dump(hparams, f, indent=2)

    # Start training
    print(f"Starting training for {epochs} epochs...")
    trainer.run(train_loader, max_epochs=epochs)
    print("Training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="custom", help="Dataset type")
    parser.add_argument("--dataroot", type=str, default=".", help="Dataset root path")
    parser.add_argument("--download", action="store_true", help="Download dataset")
    parser.add_argument("--augment", action="store_true", help="Augment dataset")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--eval_batch_size", type=int, default=32, help="Eval batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--image_size", type=int, default=32, help="Image size")
    parser.add_argument("--hidden_channels", type=int, default=256, help="Hidden channels")
    parser.add_argument("--K", type=int, default=16, help="Number of flow steps")
    parser.add_argument("--L", type=int, default=2, help="Number of levels")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="output", help="Output directory")
    parser.add_argument("--y_condition", action="store_true", help="Use class conditioning")

    # Set defaults for other parameters
    parser.add_argument("--saved_model", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--actnorm_scale", type=float, default=1.0)
    parser.add_argument("--flow_permutation", type=str, default="invconv")
    parser.add_argument("--flow_coupling", type=str, default="additive")
    parser.add_argument("--LU_decomposed", action="store_true")
    parser.add_argument("--learn_top", action="store_true")
    parser.add_argument("--y_weight", type=float, default=0.01)
    parser.add_argument("--max_grad_clip", type=float, default=0)
    parser.add_argument("--max_grad_norm", type=float, default=0)
    parser.add_argument("--n_workers", type=int, default=2)
    parser.add_argument("--cuda", action="store_true", default=True)
    parser.add_argument("--n_init_batches", type=int, default=8)
    parser.add_argument("--saved_optimizer", type=str, default="")
    parser.add_argument("--warmup", type=int, default=0)

    args = parser.parse_args()

    main(**vars(args))
