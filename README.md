````markdown
# AL-JSTE

AL-JSTE is a traffic flow forecasting framework for multi-step spatio-temporal prediction. It integrates temporal decoupling, dynamic graph learning, graph-convolutional recurrent encoding, and adversarial alignment into a unified model for traffic forecasting.

---

## Highlights

- A unified framework for multi-step traffic flow forecasting
- Temporal decoupling for heterogeneous trend and fluctuation modeling
- Dynamic adaptive graph generation for time-varying spatial dependency learning
- Graph-convolutional recurrent encoder for spatio-temporal representation learning
- Adversarial dynamic trend alignment for improving forecasting realism and consistency

---

## Framework

AL-JSTE consists of four main components:

- **TDL**: Temporal Decoupling Layer
- **DAGG**: Dynamic Adaptive Graph Generation
- **DGC-GRU**: Dynamic Graph Convolutional GRU Encoder
- **ADTA**: Adversarial Dynamic Trend Alignment

The model first decomposes the input traffic sequence into low-frequency and high-frequency components, then learns dynamic spatial relationships through adaptive graph construction, encodes spatio-temporal dependencies with a graph-convolutional recurrent architecture, and finally improves prediction quality through adversarial alignment.

<p align="center">
  <img src="./figures/framework.png" alt="AL-JSTE Framework" width="85%">
</p>

> Put the framework figure in `figures/framework.png` if needed.

---

## Repository Structure

```text
AL-JSTE/
├── main.py
├── trainer.py
├── dataloader.py
├── generator.py
├── discriminator.py
├── adj_dis_matrix.py
├── metrics.py
├── norm.py
├── util.py
├── data/
│   └── README.md
├── config/
│   └── README.md
├── log/
└── README.md
````

---

## Model Architecture

### 1. Temporal Decoupling Layer

The input traffic sequence is decomposed into low-frequency and high-frequency components through wavelet-based decomposition. These components are modeled separately and then fused to obtain a temporally enhanced representation.

### 2. Dynamic Adaptive Graph Generation

Instead of using a static graph only, AL-JSTE learns dynamic node relations from trainable node embeddings and temporal embeddings, which enables adaptive spatial dependency modeling.

### 3. DGC-GRU Encoder

The encoder integrates dynamic graph convolution into the GRU structure to capture both sequential temporal evolution and dynamic spatial interaction.

### 4. Adversarial Dynamic Trend Alignment

Two discriminators are introduced to align the generated prediction sequence with the real sequence:

* **Trend Discriminator** for temporal trend consistency
* **Correlation Discriminator** for spatial correlation consistency

---

## Environment

### Requirements

* Python 3.8+
* PyTorch
* NumPy
* PyWavelets

### Installation

```bash
pip install torch numpy pywavelets
```

---

## Datasets

This project supports the following benchmark datasets:

* PEMS03
* PEMS04
* PEMS07
* PEMS08
* METR-LA
* PEMS-Bay

The datasets can be obtained from typical traffic forecasting baseline models or their public repositories, such as:

* STSGCN
* STGCN
* ASTGCN
* Graph WaveNet

Please place the processed dataset files in the `data/` directory according to the dataset names used in the code and configuration files.

### Example Directory Structure

```text
data/
├── PEMS03/
├── PEMS04/
├── PEMS07/
├── PEMS08/
├── METR-LA/
└── PEMS-Bay/
```

---

## Configuration

Configuration files should be placed in the `config/` directory.

### Example

```text
config/
├── PEMS03.conf
├── PEMS04.conf
├── PEMS07.conf
├── PEMS08.conf
├── METR-LA.conf
└── PEMS-Bay.conf
```

Each configuration file typically includes:

* dataset settings
* model hyperparameters
* training settings
* evaluation settings
* logging settings

---

## Quick Start

### 1. Prepare datasets

Download and preprocess the benchmark datasets, then place them in the `data/` directory.

### 2. Prepare configuration files

Create the corresponding `.conf` files in the `config/` directory.

### 3. Train the model

```bash
python main.py
```

### 4. Test the model

Set the running mode to `test` in `main.py`, then run:

```bash
python main.py
```

---

## Main Files

### `generator.py`

Core model implementation, including:

* `ALJSTE`
* `TDL`
* `DAGG`
* `DGCGRUEncoder`
* `DGCGRUCell`

### `discriminator.py`

Adversarial alignment module, including:

* `TrendDiscriminator`
* `CorrelationDiscriminator`

### `trainer.py`

Training, validation, and testing pipeline.

### `dataloader.py`

Dataset loading, normalization, and sequence sample generation.

### `adj_dis_matrix.py`

Graph structure and distance matrix construction.

### `metrics.py`

Evaluation metrics for multi-step forecasting.

### `norm.py`

Normalization utilities.

### `util.py`

Training utilities, logging, device setup, and reproducibility settings.

---

## Running Output

The framework saves logs, model checkpoints, and prediction results during training and testing.

### Example Output Structure

```text
log/
└── <dataset>/
    └── <timestamp>/
        ├── best_model.pth
        ├── aljste_run.log
        ├── <dataset>_true.npy
        └── <dataset>_pred.npy
```

---

## Evaluation

The framework reports forecasting performance for each prediction horizon and the averaged result across all horizons.

Typical evaluation metrics include:

* **MAE**
* **RMSE**
* **MAPE**

---

## Reproducibility

To improve reproducibility:

* random seeds are fixed in the training pipeline
* dataset paths should remain consistent with the code
* configuration files should match the selected dataset
* preprocessed benchmark datasets are recommended

---

## Citation

If you find this repository useful in your research, please cite the corresponding paper.

```bibtex
@article{aljste,
  title={AL-JSTE: A Traffic Flow Forecasting Framework with Temporal Decoupling, Dynamic Graph Learning, and Adversarial Alignment},
  author={Anonymous},
  journal={},
  year={}
}
```

---

## Acknowledgement

Part of this implementation is adapted and reorganized from publicly available traffic forecasting baselines. We thank the open-source community for providing benchmark implementations and processed datasets.

```

如果你想让它更像“已经准备投稿/公开仓库”的版本，我建议你再加两块内容，我可以直接帮你写好：

1. `Results` 小节，放一个实验结果表格占位  
2. `Framework figure / training pipeline / dataset links` 三个小节的最终版文案
```
