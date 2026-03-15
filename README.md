# AL-JSTE

AL-JSTE is a traffic flow forecasting framework for multi-step spatio-temporal prediction.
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

## Running Output

The framework saves logs, model checkpoints, and prediction results during training and testing.


## Evaluation

The framework reports forecasting performance for each prediction horizon and the averaged result across all horizons.

Typical evaluation metrics include:

* **MAE**
* **RMSE**
* **MAPE**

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
