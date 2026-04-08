# U-Net Based Anomaly Detection

A deep learning project for unsupervised anomaly detection using U-Net and Beta-VAE architectures, trained on the MVTec Anomaly Detection dataset.

## Dataset

The **MVTec Anomaly Detection Dataset** is not included in this repository due to its size (~5GB).

Download it from the official source:

- **MVTec website:** https://www.mvtec.com/company/research/datasets/mvtec-ad
- **Kaggle mirror:** https://www.kaggle.com/datasets/ipythonx/mvtec-ad

Once downloaded, extract the dataset and place it in the root of this project under the folder `mvtec_anomaly_detection/`:

```
U-Net-based-anomolous-detection/
├── mvtec_anomaly_detection/
│   ├── bottle/
│   ├── cable/
│   ├── capsule/
│   ├── carpet/
│   ├── grid/
│   ├── hazelnut/
│   ├── leather/
│   ├── metal_nut/
│   ├── pill/
│   ├── screw/
│   ├── tile/
│   ├── toothbrush/
│   ├── transistor/
│   ├── wood/
│   └── zipper/
```

## Models

- **U-Net** — supervised segmentation-based anomaly detection
- **VAE / Beta-VAE** — unsupervised reconstruction-based anomaly detection (900×900 resolution)

## Usage

Train the Beta-VAE model:

```bash
python train_and_visualize_vae_final
```

Evaluate the VAE model:

```bash
python eval_VAE.py
```
