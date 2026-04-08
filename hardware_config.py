"""
hardware_config.py
------------------
Auto-detects available hardware and returns an optimised TensorFlow
configuration for training and inference.

Supported targets
-----------------
  Apple Silicon (M1 / M2 / M3 …)  — uses tensorflow-metal when installed
  NVIDIA / CUDA GPUs               — enables mixed-float16 + XLA JIT
  CPU                              — safe fallback
"""

import platform
import tensorflow as tf


def detect_and_configure() -> dict:
    """
    Probe available devices, apply platform-specific settings in-place,
    and return a configuration dictionary.

    Returns
    -------
    dict with keys:
        hw_type          : 'apple_silicon' | 'nvidia' | 'cpu'
        device           : preferred TF device string ('/GPU:0' or '/CPU:0')
        batch_size       : recommended base batch size (int)
        mixed_precision  : bool — True if float16 policy was activated
        jit_compile      : bool — pass directly to Model.compile()
    """
    system  = platform.system()   # 'Darwin', 'Linux', 'Windows'
    machine = platform.machine()  # 'arm64' on Apple Silicon Macs
    gpus    = tf.config.list_physical_devices('GPU')

    # Allow TF to grow GPU memory incrementally — avoids grabbing all VRAM
    # at init and prevents OOM errors on shared / multi-process systems.
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # Device already initialised; setting has no effect

    # ── Apple Silicon (M1 / M2 / M3) ─────────────────────────────────────────
    if system == 'Darwin' and machine == 'arm64':
        if gpus:
            print(f"[HW] Apple Silicon + Metal GPU  ({len(gpus)} device(s))")
        else:
            print("[HW] Apple Silicon detected — Metal GPU not found.")
            print("     Install with:  pip install tensorflow-metal")
        return {
            'hw_type'        : 'apple_silicon',
            'device'         : '/GPU:0' if gpus else '/CPU:0',
            # Unified memory (shared CPU/GPU pool) lets us use larger batches
            # without VRAM overflow — safe to double versus a discrete GPU.
            'batch_size'     : 32,
            # Metal's float16 support is incomplete in current TF releases;
            # keeping float32 avoids silent NaNs and kernel-not-found errors.
            'mixed_precision': False,
            # XLA JIT compilation is not supported on the Metal backend.
            'jit_compile'    : False,
        }

    # ── NVIDIA / CUDA ─────────────────────────────────────────────────────────
    if gpus:
        names = [g.name for g in gpus]
        print(f"[HW] NVIDIA/CUDA GPU(s) detected: {names}")
        # float16 mixed precision gives ~2× throughput on Ampere+ (RTX 30 / 40
        # series) with tensor cores and no meaningful accuracy regression for
        # image reconstruction.  The final output layer uses dtype='float32'
        # explicitly to keep predictions numerically stable.
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        print("[HW] Mixed precision (float16) enabled.")
        return {
            'hw_type'        : 'nvidia',
            'device'         : '/GPU:0',
            'batch_size'     : 16,
            'mixed_precision': True,
            # XLA JIT fuses ops into optimised CUDA kernels — measurable
            # speed-up for the conv-heavy U-Net on NVIDIA hardware.
            'jit_compile'    : True,
        }

    # ── CPU fallback ──────────────────────────────────────────────────────────
    print("[HW] No GPU detected — running on CPU.")
    return {
        'hw_type'        : 'cpu',
        'device'         : '/CPU:0',
        'batch_size'     : 8,
        'mixed_precision': False,
        'jit_compile'    : False,
    }
