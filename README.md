# GNN vs. XGBoost: Molecular Property Prediction (QM9)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Geometric-orange)
![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-green)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## Project Overview
This repository contains a robust benchmarking framework comparing **Graph Neural Networks (GNNs)** against traditional **Gradient Boosting (XGBoost)** for regression tasks on the **QM9 dataset** (quantum chemistry properties).
The goal was to evaluate whether modern Deep Learning on graphs provides significant advantages over established tabular ML methods.

## Key Features

### 1. Advanced Data Processing
* **Custom Dataset Creation:** Processed raw SMILES strings from the DeepChem QM9 distribution using **RDKit**.
* **Graph Featurization:** Manually extracted atomic features (atomic number, hybridization, aromaticity) and bond features to construct `torch_geometric` Data objects.
* **Tabular Featurization:** Generated **Morgan Fingerprints** (Radius 2, 2048 bits) to give XGBoost a robust structural representation of the molecules.

### 2. Model Architectures
* **5 GNN Variants:** Implemented GCN, GraphSAGE, GAT (v2), GIN, and GINE from scratch.
* **XGBoost Baseline:** Utilized Histogram-based tree methods with GPU acceleration support.

### 3. Robust Training Pipeline
* **Modular Design:** Clean separation of concerns in `src/` (Dataset, Loader, Models, Trainer, Visualizer).
* **Experiment Tracking:** Fully integrated with **MLflow** to log metrics (R², MAE, Loss) and model artifacts automatically.
* **Best Practices:** Implemented **Early Stopping**, **ReduceLROnPlateau**, and **Best Model Checkpointing** (saving the best weights instead of the last epoch's).

## Repository Structure
```text
├── notebooks/
│   ├── QM9_EDA_Pre_Processing.ipynb  # Raw SMILES -> Data Cleaning -> RDKit Featurization -> PyG Data
│   └── QM9_GNN_XGBoost_Training.ipynb # Master training loop & visualization
├── src/
│   ├── dataset.py       # Custom PyG dataset wrapper
│   ├── dataloading.py   # Data splitters and loaders
│   ├── models.py        # PyTorch implementations of GCN, GAT, GIN, etc.
│   ├── trainer.py       # Training loops, Checkpointing, and MLflow logging
│   └── visualizer.py    # Fetches MLflow runs to plot comparison charts
├── requirements.txt     # Basic dependencies (No Torch/PyG)
└── README.md
````

## Methodology & Design Choices

### 1\. Data Strategy

Unlike standard benchmarks that use pre-processed tensors, this project builds the graph data from scratch to allow full control over feature engineering.

  * **GNN Input:** Node features (Atom type, Hybridization, etc.) + Edge Indices.
  * **XGBoost Input:** Morgan Fingerprints (2048 bits). This ensures the tabular model has access to topological information (rings, functional groups), making it a competitive baseline.

### 2\. Hyperparameter Standardization (Fair Comparison)

To ensure the comparison focused on *architecture* rather than *parameter count*, we standardized capacity:

  * **GNNs (Hidden Dim=64, Layers=3):**
      * *Why 64?* The input feature size is small (12). 64 provides sufficient embedding space without exploding parameter count.
      * *Why 3 Layers?* QM9 molecules are small (\~18 atoms). A 3-layer GNN covers the entire receptive field. Deeper networks (6+) often suffer from oversmoothing on this dataset.
  * **XGBoost (n\_estimators=5000, Early Stopping):**
      * We set a high ceiling for trees but enabled Early Stopping (patience=50). This allows the model to train as long as it learns, preventing underfitting.

## Results: GNN vs. XGBoost

The following table summarizes the **Test $R^2$ Scores** (Higher is better) across 3 target properties.

| Model     |   Target 0 (Gap: HOMO-LUMO Gap) |   Target 1 ($\mu$: Dipole Moment) |   Target 2 ($U_0$: Internal Energy) |
|:----------|-----------------:|----------------:|----------------:|
| GCN       |           0.7577 |          0.5513 |          0.6155 |
| GraphSAGE |           0.8255 |          0.6224 |          0.6301 |
| GAT       |           0.7808 |          0.6381 |          0.6121 |
| GIN       |           0.8955 |          0.6888 |          0.9993 |
| GINE      |           0.9003 |          0.7518 |          0.9997 |
| XGBoost   |           0.9562 |          0.7641 |          0.7804 |

## Analysis

### 1. Target 2 ($U_0$): Internal Energy
**Observation:** GIN and GINE achieved near-perfect accuracy ($R^2 \approx 0.999$), while GCN, GAT, and GraphSAGE struggled significantly ($R^2 \approx 0.61$).

**Analysis:**
* **Extensive vs. Intensive Properties:** Internal Energy ($U_0$) is an **extensive property**, meaning it scales with the size of the molecule (additive sum of atomic/bond energies).
* **The Pooling Bottleneck:** The standard implementations of GCN, GAT, and GraphSAGE typically utilize **Mean Pooling** (`global_mean_pool`). Averaging node features destroys information about molecular size, making it difficult for the model to predict total energy.
* **Why GIN Wins:** GIN and GINE utilize **Sum Pooling** (`global_add_pool`). This mathematically aligns with the additive nature of $U_0$, allowing the model to effectively "count" atoms and bonds to derive the total energy. This validates the theoretical expressiveness of GIN for graph isomorphism and counting tasks.

### 2. Target 0 (Gap): HOMO-LUMO Gap
**Observation:** XGBoost outperformed all GNNs ($0.956$ vs. $0.900$), though GINE came close.

**Analysis:**
* **Substructures determine Gap:** The HOMO-LUMO gap is primarily determined by electronic conjugation (e.g., alternating double bonds, aromatic rings) and specific functional groups.
* **Explicit vs. Learned Features:** XGBoost was trained on **Morgan Fingerprints**, which explicitly encode the presence of specific substructures (like benzene rings) as binary bits. This gives XGBoost a "head start" in identifying the exact patterns that dictate electronic gaps.
* **GNN Limitation:** To capture large conjugated systems, a GNN requires a receptive field that spans the entire conjugated chain. With a depth of only 3 layers, the message-passing GNNs may struggle to capture long-range electronic effects as effectively as the explicit substructure matching of fingerprints.

### 3. Target 1 ($\mu$): Dipole Moment
**Observation:** All models performed relatively poorly ($R^2 < 0.77$), with XGBoost and GINE leading slightly.

**Analysis:**
* **3D Geometry Dependence:** Dipole moment is a vector quantity heavily dependent on the **3D spatial conformation** (e.g., *cis* vs. *trans* isomers) and bond angles, not just connectivity.
* **Topological Invariance:** The GNNs used (GCN, GIN, GAT) are **topologically invariant**—they see the graph connectivity but not the 3D coordinates. Consequently, they cannot distinguish between geometric isomers that have identical connectivity but different polarities.
* **Conclusion:** Accurate prediction of Dipole Moment requires **geometric GNNs** (e.g., SchNet, DimeNet) that explicitly incorporate 3D coordinates and distances, which were outside the scope of this topological benchmark.

### Conclusion
1.  **GINE is the superior GNN:** By incorporating edge features (Bond Type) and using Sum Pooling, GINE consistently outperformed simpler GNNs like GCN.
2.  **Pooling Matters:** For extensive properties (Energy), **Sum Pooling** is non-negotiable. Mean pooling fails to capture size-dependent physics.
3.  **XGBoost is a Strong Baseline:** When equipped with structure-aware features (Morgan Fingerprints), XGBoost remains highly competitive, particularly for intensive electronic properties where specific local substructures are the dominant factors.

## Usage Instructions

### Option A: Local Setup (Windows/Linux)

We handle the installation of PyTorch and PyG **inside the notebook** to ensure the correct CUDA version is selected for your specific hardware.

1.  **Setup Virtual Environment:**
    Open your terminal in the project folder:

    ```bash
    # Create environment
    python -m venv qm9_venv

    # Activate (Windows)
    .\qm9_venv\Scripts\activate
    # Activate (Linux/Mac)
    source qm9_venv/bin/activate
    ```

2.  **Install Basic Dependencies:**
    Install the standard libraries first.

    ```bash
    pip install -r requirements.txt
    ```

    *(Note: `requirements.txt` only contains lightweight libs like pandas, rdkit, mlflow. It excludes Torch/PyG to prevent version conflicts.)*

3.  **Register your activated virtual environment as a new kernel in Jupyter:**
    Replace "myenv" with the name you chose for your environment:
    ```bash
    python -m ipykernel install --user --name=myenv --display-name="Python (myenv)"
    ```

4.  **Run the Notebook:**

    ```bash
    jupyter notebook
    ```
      * Navigate to the `notebooks/` folder and open the 2 notebooks and follow along
      * Choose the kernel you created from the list
      * **Crucial Step:** In the first cell of the notebook, update the `cd` command to point to your project's root directory:
        ```python
        %cd "C:/Path/To/Your/QM9-GNN-vs-XGBoost"
        ```
      * Run the installation cells inside the notebook. It will install PyTorch and PyTorch Geometric.

**Note on Speed (Windows Users):**
If you are using **Python 3.13**, the installation will run in "Standard Mode" (slightly slower) because optimized sparse kernels (`torch_scatter`) are not yet pre-built for 3.13.
  * **For Maximum Speed:** Use Python 3.11 and uncomment, then run the commented cell to install torch_scatter etc. libraries with the correct pytorch version in the index 
  * **For Convenience:** Python 3.13 works perfectly fine, just ignore any "scatter not found" warnings.

### Option B: Google Colab

1.  Upload the entire repository folder to your Google Drive.
2.  Open the 2 notebooks in Colab.
3.  Start with QM9_EDA_Pre_Processing.ipynb and go to QM9_GNN_XGBoost_Training.ipynb

##  Contribution

Feel free to open issues or pull requests to add new architectures (e.g., MPNN, SchNet) or additional molecular datasets.
