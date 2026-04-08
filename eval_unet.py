"""
eval_unet.py
------------
Interactive inspector for the trained U-Net autoencoder.

Select a category from the radio buttons, navigate with Previous / Next,
and inspect the 5-panel analysis for every test image:

  1. Original image
  2. U-Net reconstruction
  3. Anomaly error heatmap
  4. Ground-truth mask
  5. Predicted anomaly mask  (top-N% of pixel errors)

Weights are loaded from  <category>_unet_weights.weights.h5
(saved by train_unet.py).

Run
---
    python eval_unet.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib.widgets import Button, RadioButtons
from tensorflow.keras.utils import img_to_array, load_img

from hardware_config import detect_and_configure
from train_unet import build_unet, IMAGE_SIZE, CHANNELS

# ── Configuration ─────────────────────────────────────────────────────────────
AVAILABLE_CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather',
    'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor',
    'wood', 'zipper',
]
BASE_DIR = 'mvtec_anomaly_detection'

# Top (100 - THRESHOLD_PERCENTILE)% of pixel errors → predicted anomaly
THRESHOLD_PERCENTILE = 95


# ==============================================================================
# Data loader
# ==============================================================================

def load_test_images(base_dir: str, category: str) -> list:
    """
    Return a list of dicts, one per test image:
        { 'path': str, 'type': str, 'mask_path': str | None }
    """
    test_dir = os.path.join(base_dir, category, 'test')
    gt_dir   = os.path.join(base_dir, category, 'ground_truth')

    if not os.path.isdir(test_dir):
        print(f"[ERROR] Test directory not found: {test_dir}")
        return []

    items = []
    for folder in sorted(os.listdir(test_dir)):
        folder_path = os.path.join(test_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        for fname in sorted(f for f in os.listdir(folder_path)
                            if f.endswith('.png')):
            mask_path = None
            if folder != 'good':
                candidate = os.path.join(
                    gt_dir, folder, os.path.splitext(fname)[0] + '_mask.png')
                if os.path.exists(candidate):
                    mask_path = candidate
            items.append({
                'path'     : os.path.join(folder_path, fname),
                'type'     : folder,
                'mask_path': mask_path,
            })

    print(f"Loaded {len(items)} test images for '{category}'.")
    return items


# ==============================================================================
# Interactive viewer
# ==============================================================================

class UNetInspector:
    """Matplotlib-based interactive viewer for U-Net anomaly inspection."""

    def __init__(self, model: tf.keras.Model, categories: list):
        self.model      = model
        self.categories = categories
        self.image_info = []
        self.category   = None
        self.idx        = 0

        # ── Layout ────────────────────────────────────────────────────────────
        self.fig, self.axs = plt.subplots(1, 5, figsize=(22, 5))
        self.fig.subplots_adjust(left=0.22, bottom=0.18)

        ax_radio = self.fig.add_axes([0.01, 0.25, 0.16, 0.60])
        self.radio = RadioButtons(ax_radio, self.categories)
        self.radio.on_clicked(self._load_category)

        ax_prev = self.fig.add_axes([0.40, 0.04, 0.09, 0.08])
        ax_next = self.fig.add_axes([0.52, 0.04, 0.09, 0.08])
        self.btn_prev = Button(ax_prev, '◀  Prev')
        self.btn_next = Button(ax_next, 'Next  ▶')
        self.btn_prev.on_clicked(self._prev)
        self.btn_next.on_clicked(self._next)

        self._set_nav_visible(False)
        self._show_welcome()
        plt.show()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _set_nav_visible(self, visible: bool):
        self.btn_prev.ax.set_visible(visible)
        self.btn_next.ax.set_visible(visible)
        self.fig.canvas.draw_idle()

    def _show_welcome(self):
        for ax in self.axs:
            ax.cla(); ax.axis('off')
        self.fig.suptitle(
            'U-Net Anomaly Inspector\nSelect a category from the left panel.',
            fontsize=15)
        self.fig.canvas.draw_idle()

    def _show_error(self, msg: str):
        for ax in self.axs:
            ax.cla(); ax.axis('off')
        self.fig.suptitle(msg, color='red', fontsize=13)
        self.fig.canvas.draw_idle()

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _load_category(self, category: str):
        self.category = category
        self._set_nav_visible(False)
        print(f"\n--- Loading category: '{category}' ---")

        weights_path = f'{category}_unet_weights.weights.h5'
        try:
            self.model.load_weights(weights_path)
            print(f"Weights loaded from '{weights_path}'.")
        except (FileNotFoundError, OSError):
            self._show_error(
                f"Weights not found: '{weights_path}'\n"
                f"Run:  python train_unet.py --category {category}")
            self.image_info = []
            return

        self.image_info = load_test_images(BASE_DIR, category)
        if not self.image_info:
            self._show_error(f"No test images found for '{category}'.")
            return

        self.idx = 0
        self._set_nav_visible(True)
        self._render()

    def _prev(self, _event):
        if self.image_info:
            self.idx = (self.idx - 1) % len(self.image_info)
            self._render()

    def _next(self, _event):
        if self.image_info:
            self.idx = (self.idx + 1) % len(self.image_info)
            self._render()

    # ── Core render ───────────────────────────────────────────────────────────

    def _render(self):
        info = self.image_info[self.idx]

        # Load image
        img  = load_img(info['path'], color_mode='rgb', target_size=IMAGE_SIZE)
        arr  = img_to_array(img) / 255.0
        batch = np.expand_dims(arr, 0)

        # Ground-truth mask (or blank for 'good' images)
        if info['mask_path']:
            gt  = load_img(info['mask_path'], color_mode='grayscale',
                           target_size=IMAGE_SIZE)
            gt_arr = img_to_array(gt) / 255.0
        else:
            gt_arr = np.zeros((*IMAGE_SIZE, 1), dtype='float32')

        # Reconstruct + compute error
        recon     = self.model.predict(batch, verbose=0)
        error_map = np.mean(np.abs(batch - recon), axis=-1).squeeze()
        threshold = np.percentile(error_map, THRESHOLD_PERCENTILE)
        pred_mask = (error_map > threshold).astype('float32')

        # Draw panels
        panels = [
            ('1. Original',        arr,              'viridis'),
            ('2. Reconstruction',  recon.squeeze(),  'viridis'),
            ('3. Error Heatmap',   error_map,        'jet'),
            ('4. Ground Truth',    gt_arr.squeeze(), 'gray'),
            (f'5. Predicted Mask\n(>{THRESHOLD_PERCENTILE}th pct)',
             pred_mask, 'gray'),
        ]
        for ax, (title, im, cmap) in zip(self.axs, panels):
            ax.cla()
            ax.imshow(im, cmap=cmap)
            ax.set_title(title, fontsize=10)
            ax.axis('off')

        # Fix heatmap colour scale for consistent comparison across images
        self.axs[2].images[0].set_clim(0, error_map.max() or 1.0)

        self.fig.suptitle(
            f"Category: '{self.category}'  |  "
            f"{self.idx + 1}/{len(self.image_info)}  |  "
            f"Type: '{info['type']}'",
            fontsize=14,
        )
        self.fig.canvas.draw_idle()


# ==============================================================================
# Entry point
# ==============================================================================

if __name__ == '__main__':
    print("\n--- U-Net Anomaly Inspector ---")
    HW = detect_and_configure()
    print(f"Hardware: {HW['hw_type']}  |  device: {HW['device']}\n")

    # Build model structure (weights are loaded lazily when a category is selected)
    model = build_unet((*IMAGE_SIZE, CHANNELS))
    model.build(input_shape=(None, *IMAGE_SIZE, CHANNELS))
    print("Model structure ready.  Select a category in the GUI to load weights.\n")

    UNetInspector(model, AVAILABLE_CATEGORIES)
    print("\n--- Inspector closed ---")
