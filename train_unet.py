"""
train_unet.py
-------------
Trains a fully-convolutional U-Net autoencoder for anomaly detection
on the MVTec Anomaly Detection dataset.

Key improvements over the original plain autoencoder
-----------------------------------------------------
  * Proper skip connections — spatial detail flows from encoder to decoder,
    critical for localising subtle texture defects (e.g. carpet holes).
  * RGB input  — colour-based defects (carpet/colour, tile/crack) are now
    visible; the original grayscale model missed them entirely.
  * No Dense bottleneck — the old 131 k→128→131 k Dense pair destroyed all
    spatial structure and accounted for ~33 M of the 34 M parameters.  The
    new model is fully convolutional; the bottleneck is spatial (16×16×512).
  * Combined SSIM + L1 loss — SSIM captures structural/texture fidelity that
    plain MSE misses, improving reconstruction quality on repeating patterns.
  * Hardware-aware — calls hardware_config.detect_and_configure() to apply
    Metal (Apple Silicon), CUDA mixed-precision (NVIDIA), or CPU settings.

Usage (CLI)
-----------
    python train_unet.py --category bottle
    python train_unet.py --category carpet --epochs 150 --image-size 256

Usage (import)
--------------
    from train_unet import build_unet, ssim_l1_loss, load_data, train_category
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                        ReduceLROnPlateau)
from tensorflow.keras.layers import (Activation, BatchNormalization,
                                     Concatenate, Conv2D, Dropout, Input,
                                     MaxPooling2D, UpSampling2D)
from tensorflow.keras.models import Model
from tensorflow.keras.utils import img_to_array, load_img

from hardware_config import detect_and_configure

# ── Defaults ──────────────────────────────────────────────────────────────────
BASE_DIR   = 'mvtec_anomaly_detection'
IMAGE_SIZE = (256, 256)
CHANNELS   = 3          # RGB
LR         = 1e-4
EPOCHS     = 100


# ==============================================================================
# Model
# ==============================================================================

def _conv_block(x, filters: int, dropout_rate: float = 0.0):
    """Two Conv2D → BN → ReLU layers, optionally followed by Dropout."""
    for _ in range(2):
        x = Conv2D(filters, 3, padding='same', use_bias=False)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
    if dropout_rate > 0.0:
        x = Dropout(dropout_rate)(x)
    return x


def build_unet(input_shape: tuple = (256, 256, 3)) -> Model:
    """
    Fully-convolutional U-Net autoencoder.

    Architecture (256×256 RGB input)
    ---------------------------------
    Encoder  : 4 × (2×Conv + MaxPool) — 32 / 64 / 128 / 256 filters
    Bottleneck: 2×Conv (512 filters, Dropout 0.3) at 16×16 spatial
    Decoder  : 4 × (UpSample + skip Concatenate + 2×Conv)
    Output   : Conv2D(3, 1×1, sigmoid) — dtype float32 for mixed-prec safety

    Skip connections pass feature maps from each encoder level directly to
    the matching decoder level, giving the decoder fine spatial context that
    the compressed bottleneck alone cannot retain.
    """
    inputs = Input(shape=input_shape)

    # ── Encoder ───────────────────────────────────────────────────────────────
    c1 = _conv_block(inputs, 32)             # 256×256×32
    p1 = MaxPooling2D()(c1)                  # 128×128×32

    c2 = _conv_block(p1, 64)                 # 128×128×64
    p2 = MaxPooling2D()(c2)                  # 64×64×64

    c3 = _conv_block(p2, 128)                # 64×64×128
    p3 = MaxPooling2D()(c3)                  # 32×32×128

    c4 = _conv_block(p3, 256)               # 32×32×256
    p4 = MaxPooling2D()(c4)                  # 16×16×256

    # ── Bottleneck ────────────────────────────────────────────────────────────
    # Spatial size: 16×16.  Dropout regularises the most compressed
    # representation, preventing the model from memorising training images.
    c5 = _conv_block(p4, 512, dropout_rate=0.3)   # 16×16×512

    # ── Decoder ───────────────────────────────────────────────────────────────
    u6 = UpSampling2D()(c5)                  # 32×32×512
    u6 = Concatenate()([u6, c4])             # 32×32×768  (skip from c4)
    c6 = _conv_block(u6, 256)                # 32×32×256

    u7 = UpSampling2D()(c6)                  # 64×64×256
    u7 = Concatenate()([u7, c3])             # 64×64×384  (skip from c3)
    c7 = _conv_block(u7, 128)                # 64×64×128

    u8 = UpSampling2D()(c7)                  # 128×128×128
    u8 = Concatenate()([u8, c2])             # 128×128×192 (skip from c2)
    c8 = _conv_block(u8, 64)                 # 128×128×64

    u9 = UpSampling2D()(c8)                  # 256×256×64
    u9 = Concatenate()([u9, c1])             # 256×256×96  (skip from c1)
    c9 = _conv_block(u9, 32)                 # 256×256×32

    # dtype='float32' keeps the final activations in full precision even when
    # the rest of the graph runs in float16 (NVIDIA mixed-precision mode).
    outputs = Conv2D(CHANNELS, 1, activation='sigmoid',
                     dtype='float32', name='output')(c9)

    return Model(inputs, outputs, name='unet_autoencoder')


# ==============================================================================
# Loss
# ==============================================================================

def ssim_l1_loss(y_true, y_pred):
    """
    Combined SSIM + L1 loss.

    Weights (0.84 / 0.16) follow the MS-SSIM+L1 paper and are well-validated
    for image reconstruction.  SSIM improves texture fidelity — directly
    relevant for subtle defects like carpet holes or grid tears.

    Both inputs are cast to float32 before SSIM computation; this is required
    when the model runs under mixed-precision (float16) policy.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    ssim_val = tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    l1       = tf.reduce_mean(tf.abs(y_true - y_pred))
    return 0.84 * (1.0 - ssim_val) + 0.16 * l1


# ==============================================================================
# Data
# ==============================================================================

def load_data(category: str, base_dir: str = BASE_DIR,
              image_size: tuple = IMAGE_SIZE, val_split: float = 0.2):
    """
    Load all 'good' (normal) training images for a given category as RGB.

    Returns
    -------
    train_imgs, val_imgs : np.ndarray, shape (N, H, W, 3), float32 in [0, 1]
    """
    train_dir   = os.path.join(base_dir, category, 'train', 'good')
    image_files = sorted(f for f in os.listdir(train_dir) if f.endswith('.png'))

    print(f"Loading {len(image_files)} images from '{train_dir}' ...")
    images = []
    for fname in image_files:
        img = load_img(os.path.join(train_dir, fname),
                       color_mode='rgb', target_size=image_size)
        images.append(img_to_array(img))

    images = np.array(images, dtype='float32') / 255.0
    train_imgs, val_imgs = train_test_split(
        images, test_size=val_split, random_state=42)
    print(f"  Train: {len(train_imgs)}  |  Val: {len(val_imgs)}")
    return train_imgs, val_imgs


def build_datasets(train_imgs: np.ndarray, val_imgs: np.ndarray,
                   batch_size: int):
    """
    Wrap numpy arrays in tf.data pipelines with augmentation for training.

    Augmentations applied to training images only:
      - Random horizontal + vertical flip
      - Small rotation (±5°)
      - Small translation (±5 %)

    The target for both train and val is the (augmented) image itself —
    this is a reconstruction task.
    """
    augment_layer = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal_and_vertical'),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
    ], name='augmentation')

    def augment(img):
        aug = augment_layer(img, training=True)
        return aug, aug

    def identity(img):
        return img, img

    train_ds = (
        tf.data.Dataset.from_tensor_slices(train_imgs)
        .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(512)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices(val_imgs)
        .map(identity, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds


# ==============================================================================
# Training
# ==============================================================================

def compute_threshold(model: Model, val_ds, percentile: float = 95.0) -> float:
    """
    Compute the anomaly decision threshold as the <percentile>-th percentile
    of per-image mean reconstruction errors on clean validation images.

    This is more principled than the original 'val_loss × 100' heuristic.
    """
    errors = []
    for img_batch, _ in val_ds:
        preds = model.predict(img_batch, verbose=0)
        batch_errors = np.mean(
            np.abs(img_batch.numpy().astype('float32') - preds), axis=(1, 2, 3))
        errors.extend(batch_errors.tolist())
    errors = np.array(errors)
    threshold = float(np.percentile(errors, percentile))
    print(f"Threshold ({percentile}th pct of val errors): {threshold:.6f}")
    print(f"  mean={errors.mean():.6f}  std={errors.std():.6f}")
    return threshold


def train_category(category: str,
                   base_dir: str  = BASE_DIR,
                   image_size: tuple = IMAGE_SIZE,
                   epochs: int    = EPOCHS,
                   hw: dict       = None) -> tuple:
    """
    Full training pipeline for one MVTec category.

    Returns
    -------
    model     : trained Keras Model
    history   : Keras History object
    threshold : float anomaly decision threshold (95th pct of val errors)
    """
    if hw is None:
        hw = detect_and_configure()

    # ── Data ──────────────────────────────────────────────────────────────────
    train_imgs, val_imgs = load_data(category, base_dir, image_size)
    train_ds, val_ds     = build_datasets(train_imgs, val_imgs, hw['batch_size'])

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_unet((*image_size, CHANNELS))
    model.compile(
        optimizer   = tf.keras.optimizers.Adam(LR),
        loss        = ssim_l1_loss,
        jit_compile = hw['jit_compile'],
    )

    weights_path = f'{category}_unet_weights.weights.h5'
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, min_lr=1e-6, verbose=1),
        ModelCheckpoint(weights_path, monitor='val_loss',
                        save_best_only=True, save_weights_only=True, verbose=0),
    ]

    print(f"\n--- Training U-Net: '{category}' | device={hw['device']} "
          f"| batch={hw['batch_size']} | jit={hw['jit_compile']} ---")
    history = model.fit(
        train_ds,
        epochs          = epochs,
        validation_data = val_ds,
        callbacks       = callbacks,
    )
    print("--- Training complete ---")

    # ── Threshold ─────────────────────────────────────────────────────────────
    threshold = compute_threshold(model, val_ds)

    return model, history, threshold


# ==============================================================================
# Visualisation
# ==============================================================================

def plot_loss(history, category: str, save_path: str = None):
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history.history['loss'],     label='Train')
    ax.plot(history.history['val_loss'], label='Val')
    ax.set_title(f'U-Net Loss — {category}', fontsize=14)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('SSIM + L1 Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def evaluate_image(model: Model, image_path: str,
                   gt_mask_path: str  = None,
                   threshold: float   = 0.02,
                   image_size: tuple  = IMAGE_SIZE):
    """
    Load one test image, reconstruct it, and produce a 5-panel figure:
      Original | Ground Truth | Reconstruction | Error Heatmap | Predicted Mask
    """
    label = (f"{os.path.basename(os.path.dirname(image_path))}"
             f"/{os.path.basename(image_path)}")
    print(f"\n--- Evaluating: {label} ---")

    img      = load_img(image_path, color_mode='rgb', target_size=image_size)
    arr      = img_to_array(img) / 255.0
    batch    = np.expand_dims(arr, 0)

    if gt_mask_path and os.path.exists(gt_mask_path):
        gt     = load_img(gt_mask_path, color_mode='grayscale',
                          target_size=image_size)
        gt_arr = img_to_array(gt) / 255.0
    else:
        gt_arr = np.zeros((*image_size, 1), dtype='float32')

    recon     = model.predict(batch, verbose=0)
    error_map = np.mean(np.abs(batch - recon), axis=-1).squeeze()
    pred_mask = (error_map > threshold).astype('float32')
    mean_err  = float(error_map.mean())

    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    panels = [
        ('Original',        arr,              'viridis'),
        ('Ground Truth',    gt_arr.squeeze(), 'gray'),
        ('Reconstruction',  recon.squeeze(),  'viridis'),
        ('Error Heatmap',   error_map,        'jet'),
        (f'Predicted Mask\n(thr={threshold:.4f})', pred_mask, 'gray'),
    ]
    for ax, (title, im, cmap) in zip(axes, panels):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis('off')

    verdict = 'ANOMALY' if mean_err > threshold else 'NORMAL'
    fig.suptitle(f"{label}  —  mean err {mean_err:.5f}  [{verdict}]",
                 fontsize=13)
    plt.tight_layout()
    plt.show()
    return mean_err


# ==============================================================================
# CLI entry-point
# ==============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train U-Net autoencoder on one MVTec category.')
    parser.add_argument('--category',   default='bottle',
                        help='MVTec category name (default: bottle)')
    parser.add_argument('--base-dir',   default=BASE_DIR,
                        help='Path to mvtec_anomaly_detection/ (default: ./mvtec_anomaly_detection)')
    parser.add_argument('--image-size', type=int, default=256,
                        help='Square image size in pixels (default: 256)')
    parser.add_argument('--epochs',     type=int, default=EPOCHS,
                        help=f'Max training epochs (default: {EPOCHS})')
    args = parser.parse_args()

    hw    = detect_and_configure()
    size  = (args.image_size, args.image_size)

    model, history, threshold = train_category(
        category   = args.category,
        base_dir   = args.base_dir,
        image_size = size,
        epochs     = args.epochs,
        hw         = hw,
    )

    plot_loss(history, args.category,
              save_path=f'{args.category}_unet_loss.png')

    # Quick sanity checks on a few test images
    test_dir = os.path.join(args.base_dir, args.category, 'test')
    gt_dir   = os.path.join(args.base_dir, args.category, 'ground_truth')

    for subfolder in sorted(os.listdir(test_dir)):
        folder_path = os.path.join(test_dir, subfolder)
        if not os.path.isdir(folder_path):
            continue
        sample = os.path.join(folder_path, '000.png')
        if not os.path.exists(sample):
            continue
        gt_path = None
        if subfolder != 'good':
            gt_path = os.path.join(gt_dir, subfolder, '000_mask.png')
        evaluate_image(model, sample, gt_path, threshold, size)
