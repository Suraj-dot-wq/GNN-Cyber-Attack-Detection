# 🛡️ GNN-Based Cyber Attack Detection and Prevention in IoT Networks

**A Graph Neural Network-based cybersecurity research project for detecting malicious network traffic, assessing attack risks, and simulating preventive security responses in IoT environments.**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-red?logo=pytorch" />
  <img src="https://img.shields.io/badge/Framework-PyTorch%20Geometric-orange" />
  <img src="https://img.shields.io/badge/Dataset-CIC--IoT--2023-green" />
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Project-Research-purple" />
</p>

---

## 📌 1. Project Overview

The rapid growth of Internet of Things (IoT) devices has increased the attack surface of modern networks. IoT environments are vulnerable to several cyber threats, including DDoS attacks, scanning, spoofing, brute-force attacks, and other malicious network activities.

Traditional Machine Learning approaches primarily analyze network traffic as independent records, often overlooking the relationships and communication patterns between devices.

This project explores **Graph Neural Networks (GNNs)** for cyber attack detection by representing network traffic as interconnected graph structures.

Using the CIC-IoT-2023 dataset, the project compares classical Machine Learning algorithms with Graph Neural Network architectures, including:

- Logistic Regression
- XGBoost
- Multi-Layer Perceptron (MLP)
- GraphSAGE
- Graph Attention Network (GAT)

The system also includes new-traffic inference, attack risk assessment, and a simulation-only prevention mechanism through an interactive Streamlit dashboard.

## 🎯 2. Project Objectives

- Analyze and preprocess real-world IoT network traffic.
- Identify malicious network activities using Machine Learning.
- Represent network communication relationships using graph structures.
- Implement and compare GraphSAGE and GAT architectures.
- Evaluate classical ML models against graph-based learning approaches.
- Perform inference on new network traffic samples.
- Calculate attack risk levels based on model predictions and confidence.
- Simulate preventive security actions for detected threats.
- Develop an interactive cybersecurity monitoring dashboard.

## ❗ 3. Problem Statement

Traditional network intrusion detection systems often rely on individual traffic features and may fail to capture relationships between communicating devices.

In IoT environments, understanding communication patterns and network relationships can provide additional information for identifying suspicious behavior.

The objective is to investigate whether graph-based learning can improve cyber attack detection by learning from both traffic features and network relationships.

## 💡 4. Proposed Solution

The proposed system combines classical Machine Learning and Graph Neural Networks to analyze IoT network traffic.

The workflow consists of:

1. Dataset ingestion and validation.
2. Data cleaning and feature preprocessing.
3. Training, validation, and testing dataset preparation.
4. Network relationship graph construction.
5. Training classical Machine Learning models.
6. Training GraphSAGE and GAT models.
7. Hyperparameter tuning and model evaluation.
8. New network traffic inference.
9. Attack risk assessment.
10. Simulation-only prevention and response.
11. Interactive dashboard visualization.

## 🏗️ 5. System Architecture

```text
              CIC-IoT-2023 Dataset
                       |
                       v
              Data Ingestion
                       |
                       v
             Data Validation
                       |
                       v
              Data Cleaning
          (NaN, Inf, Duplicates)
                       |
                       v
             Feature Preprocessing
                       |
                       v
             Train / Validation /
                  Test Split
                       |
                       v
             Class Imbalance
                 Handling
                       |
             +---------+---------+
             |                   |
             v                   v
       Classical ML         Graph Construction
             |                   |
     +-------+-------+           v
     |       |       |      Graph Neural
     v       v       v       Networks
     LR    XGBoost   MLP          |
                                 +------+
                                 |      |
                                 v      v
                              GraphSAGE  GAT
                                 |      |
                                 +------+
                                    |
                                    v
                              Model Evaluation
                                    |
                                    v
                              Saved Artifacts
                                    |
                                    v
                           New Traffic Inference
                                    |
                                    v
                             Risk Assessment
                                    |
                                    v
                          Simulated Prevention
                                    |
                                    v
                           Streamlit Dashboard
```

## 📊 6. Dataset

**Dataset:** CIC-IoT-2023

The project uses the CIC-IoT-2023 dataset, which contains real-world IoT network traffic records representing benign and malicious network activities.

Dataset characteristics:

- Network traffic features extracted from IoT communication.
- Benign and multiple malicious traffic categories.
- Numerical network traffic attributes.
- Suitable for evaluating intrusion detection approaches.

**Dataset source:** [CIC-IoT-2023 – Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iotdataset-2023.html)

**Important:** The complete dataset is not stored in this GitHub repository because of its size.

Download the dataset separately and place the raw files inside:

```text
data/
└── raw/
    ├── *.csv
    └── ...
```

## 🧹 7. Data Preprocessing

The preprocessing pipeline includes:

- Data ingestion and schema validation.
- Missing-value handling.
- Removal or handling of infinite values.
- Duplicate record removal.
- Label validation and encoding.
- Feature selection.
- Feature scaling and normalization where required.
- Train, validation, and test splitting.
- Class imbalance analysis and handling.

All preprocessing steps should be fitted using training data only to avoid data leakage.

## 🕸️ 8. Graph Construction

A major component of this research is representing IoT network traffic as a graph.

Instead of treating every network flow as an independent record, the graph representation captures relationships between network entities.

**Graph representation:**

- Nodes: Network entities or traffic observations, depending on the selected graph design.
- Edges: Relationships derived from network communication attributes.
- Node features: Preprocessed network traffic features.
- Labels: Benign or malicious traffic classes.

The graph construction process aims to preserve meaningful network relationships while avoiding artificial connections that could introduce misleading information.

## 🤖 9. Machine Learning Models

The project evaluates classical Machine Learning models as baseline approaches.

| Model | Purpose |
|---|---|
| Logistic Regression | Linear classification baseline |
| XGBoost | Gradient-boosted decision trees |
| MLP | Neural network baseline |
| GraphSAGE | Neighborhood-based graph learning |
| GAT | Attention-based graph learning |

### Classical ML

**Logistic Regression:** Establishes a simple classification baseline.

**XGBoost:** Learns complex nonlinear patterns using gradient boosting.

**MLP:** Learns nonlinear relationships between network traffic features.

### Graph Neural Networks

**GraphSAGE (Graph Sample and Aggregate)**

Learns node representations by sampling and aggregating information from neighboring nodes.

**Graph Attention Network (GAT)**

Uses attention mechanisms to assign different importance weights to neighboring nodes during representation learning.

Both architectures are evaluated to investigate the benefits of graph-based network traffic analysis.

## 📈 10. Model Evaluation

The models are evaluated using standard classification metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Correctness of positive attack predictions |
| Recall | Ability to identify actual attacks |
| F1-score | Balance between precision and recall |
| Confusion Matrix | Classification error analysis |
| ROC-AUC | Classification discrimination capability |

The evaluation compares classical ML approaches against GraphSAGE and GAT.

Results will be reported using the same test data and a consistent evaluation methodology.

## 🔍 11. New Traffic Inference

After model training, saved model artifacts are used to classify previously unseen network traffic samples.

The inference pipeline:

1. Accepts new network traffic features.
2. Applies the saved preprocessing transformations.
3. Generates model predictions.
4. Calculates prediction confidence.
5. Identifies the predicted traffic category.
6. Passes the prediction to the risk assessment module.

## ⚠️ 12. Attack Risk Assessment

The risk assessment module analyzes model predictions and associated confidence scores to categorize potentially malicious network traffic.

Example risk categories:

| Risk Level | Description |
|---|---|
| Low | Benign or low-risk traffic |
| Medium | Suspicious traffic requiring attention |
| High | Potential malicious activity |
| Critical | High-priority suspected threat |

Risk categorization is an application-level assessment and should not be interpreted as a guarantee that an attack has occurred.

## 🛡️ 13. Simulation-Only Prevention

The project includes a simulated prevention mechanism to demonstrate how an intrusion detection system could respond to potential cyber threats.

Possible simulated responses:

- Generate security alerts.
- Flag suspicious network traffic.
- Simulate IP blocking decisions.
- Record incident information.
- Display recommended response actions.
- Maintain an incident history.

**Safety note:** The prevention module is simulation-only. It does not modify real firewall configurations, block actual IP addresses, or interfere with live network traffic.

## 📊 14. Streamlit Dashboard

The project includes an interactive Streamlit dashboard for visualizing detection results and monitoring simulated security responses.

Planned dashboard components:

- Dataset overview and statistics.
- Network traffic analysis.
- Model performance comparison.
- Graph Neural Network results.
- Benign versus malicious traffic predictions.
- New traffic inference.
- Attack risk classification.
- Simulated prevention actions.
- Incident history and security alerts.

## 🧰 15. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Graph Learning | PyTorch Geometric |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Development | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## 📁 16. Project Structure

```text
GNN-Cyber-Attack-Detection/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── graphs/
│
├── notebooks/
│   ├── data_exploration.ipynb
│   ├── preprocessing.ipynb
│   └── model_experiments.ipynb
│
├── src/
│   ├── data/
│   │   ├── ingestion.py
│   │   └── preprocessing.py
│   │
│   ├── graph/
│   │   └── graph_builder.py
│   │
│   ├── models/
│   │   ├── logistic_regression.py
│   │   ├── xgboost_model.py
│   │   ├── mlp.py
│   │   ├── graphsage.py
│   │   └── gat.py
│   │
│   ├── training/
│   │   ├── train_ml.py
│   │   └── train_gnn.py
│   │
│   ├── evaluation/
│   │   └── evaluate.py
│   │
│   ├── inference/
│   │   └── predict.py
│   │
│   └── prevention/
│       └── risk_assessment.py
│
├── artifacts/
│   ├── models/
│   └── preprocessors/
│
├── dashboard/
│   └── app.py
│
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The structure represents the intended modular organization; update filenames as the implementation evolves.*

## ⚙️ 17. Installation and Setup

### Prerequisites

- Python 3.11
- Git
- VS Code or another Python IDE
- Basic understanding of Machine Learning and Deep Learning

### Step 1: Clone the repository

```bash
git clone https://github.com/Suraj-dot-wq/GNN-Cyber-Attack-Detection.git

cd GNN-Cyber-Attack-Detection
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

Install the compatible PyTorch and PyTorch Geometric versions according to your hardware and Python environment.

### Step 4: Add the dataset

Place the downloaded CIC-IoT-2023 CSV files inside:

```text
data/raw/
```

### Step 5: Run the dashboard

```bash
streamlit run dashboard/app.py
```

*Run the dashboard after the required preprocessing and model artifacts have been generated.*

## 🧪 18. Development Roadmap

- [x] Initial project setup
- [x] CIC-IoT-2023 dataset exploration
- [ ] Data ingestion and validation
- [ ] Complete preprocessing pipeline
- [ ] Train/validation/test split
- [ ] Class imbalance handling
- [ ] Network relationship graph construction
- [ ] Logistic Regression implementation
- [ ] XGBoost implementation
- [ ] MLP implementation
- [ ] GraphSAGE implementation
- [ ] GAT implementation
- [ ] Hyperparameter tuning
- [ ] Model evaluation and comparison
- [ ] Model artifact saving
- [ ] New traffic inference
- [ ] Attack risk assessment
- [ ] Simulation-only prevention
- [ ] Streamlit dashboard integration
- [ ] Testing and documentation

*Update the checklist as each component is implemented and tested.*

## 🔮 19. Future Enhancements

- Real-time IoT traffic ingestion in a controlled test environment.
- Dynamic graph construction.
- Explainable AI for attack predictions.
- Advanced graph learning architectures.
- Multi-class attack classification.
- Improved detection of previously unseen attacks.
- Integration with SIEM platforms.
- Enhanced incident visualization and reporting.

## ⚠️ 20. Research Disclaimer

This project is developed for academic research, educational purposes, and cybersecurity experimentation.

The system is intended to demonstrate network intrusion detection, graph-based learning, attack risk assessment, and simulated security responses.

It is not a production-ready intrusion prevention system and should not be deployed to control real network infrastructure without further validation and security testing.

## 👨‍💻 21. Author

**Suraj Ghadage**

B.E. Computer Science and Design

Interested in Cloud Computing, Cybersecurity, Machine Learning, and DevOps.

- GitHub: [Suraj-dot-wq](https://github.com/Suraj-dot-wq)
- Project Repository: [GNN Cyber Attack Detection](https://github.com/Suraj-dot-wq/GNN-Cyber-Attack-Detection)

---

⭐ If you find this project interesting, consider giving the repository a star!
