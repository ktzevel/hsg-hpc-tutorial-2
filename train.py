r"""Trains ResNet-18 on CIFAR-100 on a single GPU.

Uses the standard CIFAR variant of ResNet-18, SGD with a cosine learning rate
schedule, and mixed precision on NVIDIA GPUs. Checkpoints go to
--output-dir/checkpoints/ (see save_checkpoints()), and the trained weights and
a results file to --output-dir when training ends. To continue a run, pass one
of its checkpoints to --resume:

    python train.py --epochs 30
    python train.py --epochs 30 \
        --resume outputs/cifar100/checkpoints/last.pth
"""

import argparse
import json
import pathlib
import shutil
import time

import torch
from torch import nn
import torchvision
from torchvision import transforms

# Per-channel mean and standard deviation of the CIFAR-100 training images.
MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)
NUM_CLASSES = 100


def get_device() -> torch.device:
    """Returns the best available device: CUDA GPU, Apple GPU (MPS) or CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def mixed_precision(device: torch.device) -> torch.autocast:
    """Returns a float16 autocast context, enabled only on CUDA.

    Mixed precision runs most operations in float16 on the GPU's tensor
    cores, which is much faster than float32. float16 (rather than bfloat16)
    also works on older GPUs such as the V100. On MPS and CPU everything stays
    in float32.
    """
    return torch.autocast(
        device.type, dtype=torch.float16, enabled=device.type == 'cuda'
    )


def get_dataloaders(
    data_dir: str, batch_size: int, num_workers: int
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Builds CIFAR-100 train and test loaders, downloading the data if needed.

    Args:
        data_dir: Directory the dataset is stored in (or downloaded to).
        batch_size: Number of images per batch.
        num_workers: Number of background processes that load batches.

    Returns:
        A (train_loader, test_loader) tuple. Training images are randomly
        cropped and flipped (data augmentation); test images are not.
    """
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_set = torchvision.datasets.CIFAR100(
        data_dir, train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR100(
        data_dir, train=False, download=True, transform=test_transform
    )
    loader_args = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    train_loader = torch.utils.data.DataLoader(
        train_set, shuffle=True, **loader_args
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, shuffle=False, **loader_args
    )
    return train_loader, test_loader


def build_model() -> nn.Module:
    """Returns ResNet-18 adapted to 32x32 images.

    The ImageNet version shrinks its input 4x in the first two layers, which
    throws away most of a 32x32 image. The CIFAR variant keeps the full
    resolution by using a 3x3, stride-1 first convolution and no max pooling.
    """
    model = torchvision.models.resnet18(num_classes=NUM_CLASSES)
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()
    return model


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    """Runs one pass over the training data.

    Args:
        model: The network to train.
        loader: Yields (images, labels) batches.
        optimizer: Updates the model's weights after each batch.
        scaler: Scales the loss so small float16 gradients don't round to 0.
        device: Device the model is on.

    Returns:
        The mean loss over all batches.
    """
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with mixed_precision(device):
            loss = nn.functional.cross_entropy(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> float:
    """Measures classification accuracy.

    Args:
        model: The network to evaluate.
        loader: Yields (images, labels) batches.
        device: Device the model is on.

    Returns:
        The fraction of correctly classified images, between 0 and 1.
    """
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with mixed_precision(device):
            predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()
    return correct / len(loader.dataset)


def save_checkpoint(path: pathlib.Path, checkpoint: dict) -> None:
    """Writes `checkpoint` to `path`.

    Writes to a temporary file and then renames it, so a run killed while
    saving still has its previous checkpoint.
    """
    temp_path = path.with_suffix('.tmp')
    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def save_checkpoints(
    checkpoint_dir: pathlib.Path,
    checkpoint: dict,
    is_best: bool,
    save_every: int,
) -> None:
    """Saves the checkpoint of a finished epoch.

    Every checkpoint holds the full training state, so any of them can be
    passed to --resume.

    Args:
        checkpoint_dir: The folder to write to. Gets:
            last.pth: the latest epoch, overwritten every epoch.
            best.pth: the epoch with the highest test accuracy so far.
            epoch_NNN.pth: every `save_every` epochs, kept.
        checkpoint: The training state, from make_checkpoint().
        is_best: Whether this epoch has the highest accuracy so far.
        save_every: Keep a copy every this many epochs; 0 keeps none.
    """
    last_path = checkpoint_dir / 'last.pth'
    save_checkpoint(last_path, checkpoint)
    if is_best:
        shutil.copyfile(last_path, checkpoint_dir / 'best.pth')
    epoch = checkpoint['epoch']
    if save_every and epoch % save_every == 0:
        shutil.copyfile(last_path, checkpoint_dir / f'epoch_{epoch:03d}.pth')


def make_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    history: list[dict],
    run_config: dict,
) -> dict:
    """Collects everything needed to continue training after `epoch`.

    Args:
        model: The network being trained.
        optimizer: Its optimizer.
        scheduler: Its learning rate schedule.
        scaler: Its mixed precision loss scaler.
        epoch: The last completed epoch.
        history: The results of every epoch so far.
        run_config: The settings that define this run (see main()).

    Returns:
        The checkpoint, a dictionary of tensors and plain Python values.
    """
    return {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict(),
        'epoch': epoch,
        'history': history,
        'config': run_config,
    }


def resume_training(
    path: pathlib.Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    run_config: dict,
) -> tuple[int, list[dict]]:
    """Restores the training state from a checkpoint.

    Args:
        path: A checkpoint written by save_checkpoints().
        model: The network to load the weights into.
        optimizer: Its optimizer.
        scheduler: Its learning rate schedule.
        scaler: Its mixed precision loss scaler.
        run_config: The settings of this run. They must match the saved ones,
            since e.g. the learning rate schedule depends on them.

    Returns:
        A (start_epoch, history) tuple: the first epoch still to train, and
        the results of the epochs already trained.

    Raises:
        ValueError: If the checkpoint was saved with different settings.
    """
    # load_state_dict() copies the tensors to the model's device; the
    # dictionary on the CPU is freed when this function returns.
    checkpoint = torch.load(path, map_location='cpu')
    if checkpoint['config'] != run_config:
        raise ValueError(
            f'{path} was saved with {checkpoint["config"]}, but this run '
            f'uses {run_config}. Pass the same settings to resume it.'
        )
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    # Empty if the checkpoint was written without a CUDA GPU (scaler off).
    if checkpoint['scaler']:
        scaler.load_state_dict(checkpoint['scaler'])
    return checkpoint['epoch'] + 1, checkpoint['history']


def parse_args() -> argparse.Namespace:
    """Reads the command line options."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--epochs', type=int, default=30, help='Passes over the training set.'
    )
    parser.add_argument(
        '--batch-size', type=int, default=128, help='Images per training step.'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=0.1,
        help='Peak learning rate (SGD with a cosine schedule).',
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=5e-4,
        help='L2 regularization strength.',
    )
    parser.add_argument('--seed', type=int, default=0, help='Random seed.')
    parser.add_argument(
        '--num-workers', type=int, default=4, help='Data loading processes.'
    )
    parser.add_argument(
        '--data-dir',
        default='data',
        help='Where CIFAR-100 is stored, or downloaded to.',
    )
    parser.add_argument(
        '--output-dir',
        default='outputs/cifar100',
        help='Where checkpoints, weights and results are written.',
    )
    parser.add_argument(
        '--save-every',
        type=int,
        default=10,
        help='Keep a checkpoint every this many epochs, in addition to '
        'last.pth and best.pth. 0 keeps none.',
    )
    parser.add_argument(
        '--resume',
        metavar='CHECKPOINT',
        help='Continue training from this checkpoint, e.g. '
        'outputs/cifar100/checkpoints/last.pth. Needs the same settings it was '
        'saved with.',
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be at least 1')
    if args.save_every < 0:
        parser.error('--save-every must be 0 or more')
    if args.resume and not pathlib.Path(args.resume).is_file():
        parser.error(f'--resume: no such file: {args.resume}')
    return args


def main() -> None:
    """Trains for --epochs epochs and writes the results to --output-dir."""
    args = parse_args()
    print(f'Config: {vars(args)}')
    torch.manual_seed(args.seed)
    device = get_device()
    gpu_name = None
    if device.type == 'cuda':
        gpu_name = torch.cuda.get_device_name(device)
    print(f'Device: {device}' + (f' ({gpu_name})' if gpu_name else ''))
    # Lets cuDNN pick the fastest convolution algorithms for our input size.
    torch.backends.cudnn.benchmark = True

    train_loader, test_loader = get_dataloaders(
        args.data_dir, args.batch_size, args.num_workers
    )
    model = build_model().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    # Only needed (and only enabled) with float16, i.e. on CUDA.
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')

    # The settings that define a run. Resuming a checkpoint saved with other
    # settings would silently mix two runs, so resume_training() refuses.
    run_config = dict(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )
    output_dir = pathlib.Path(args.output_dir)
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, history = 1, []
    if args.resume:
        start_epoch, history = resume_training(
            pathlib.Path(args.resume),
            model,
            optimizer,
            scheduler,
            scaler,
            run_config,
        )
        print(f'Resumed from {args.resume} after epoch {start_epoch - 1}')
    best_accuracy = max((h['test_accuracy'] for h in history), default=-1.0)

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, device
        )
        scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_start
        images_per_second = len(train_loader.dataset) / epoch_seconds
        test_accuracy = evaluate(model, test_loader, device)
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'test_accuracy': test_accuracy,
            'seconds': round(epoch_seconds, 1),
            'images_per_second': round(images_per_second),
        })
        print(
            f'Epoch {epoch}/{args.epochs}  train loss: {train_loss:.4f}  '
            f'test accuracy: {test_accuracy:.2%}  '
            f'time: {epoch_seconds:.1f}s  ({images_per_second:.0f} images/s)'
        )
        is_best = test_accuracy > best_accuracy
        best_accuracy = max(best_accuracy, test_accuracy)
        checkpoint = make_checkpoint(
            model, optimizer, scheduler, scaler, epoch, history, run_config
        )
        save_checkpoints(checkpoint_dir, checkpoint, is_best, args.save_every)

    torch.save(model.state_dict(), output_dir / 'resnet18.pth')
    results = {
        'config': vars(args),
        'device': str(device),
        'gpu': gpu_name,
        'train_seconds': round(sum(h['seconds'] for h in history), 1),
        'final_test_accuracy': history[-1]['test_accuracy'],
        'history': history,
    }
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=4)
    print(f'Saved resnet18.pth and results.json to {output_dir}/')


if __name__ == '__main__':
    main()
