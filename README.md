# Stochastic Gradient Descent for Game Recommendations 🎮📈

A comprehensive implementation and analysis of **Stochastic Gradient Descent (SGD)** optimization techniques applied to **1.88 GB of Steam game recommendation data**. This project explores the fundamental trade-offs in machine learning optimization through practical experimentation on large-scale real-world data.

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Findings & Insights](#findings--insights)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## 📊 Overview

This project implements and compares different gradient descent optimization methods on a **real-world dataset of 1.88 GB** containing over **1 million game reviews** from Steam. The notebook provides a hands-on exploration of:

- **Stochastic Gradient Descent (SGD)** variations
- **Batch size optimization** for large datasets
- **Convergence behavior** analysis
- **Performance-speed trade-offs** in machine learning

The primary goal is to demonstrate how different optimization strategies affect training time, model accuracy, and convergence stability when dealing with massive datasets.

## 🎯 Key Features

### 🔬 **Experimental Design**
- Comparison of **7 different batch sizes** (1, 8, 32, 128, 512, 2048, Full)
- Custom **memory-optimized SGD implementation**
- Comprehensive **performance metrics** (MSE, MAE, R², Training Time)
- **Visualization** of convergence patterns

### ⚡ **Performance Optimizations**
- **Vectorized NumPy operations** for speed
- **Memory-efficient data loading** (1.88 GB dataset handling)
- **Gradient computation optimization**
- **Parallel batch processing** capabilities

### 📈 **Analysis Tools**
- Loss convergence tracking
- Error distribution analysis
- Prediction accuracy visualization
- Comparative performance dashboards

## 🗃️ Dataset

### **Source**: Steam Game Recommendations
- **Size**: 1.88 GB
- **Samples**: 1,048,576 game reviews
- **Time Range**: Multi-year review history

### **Features**:
| Feature | Type | Description |
|---------|------|-------------|
| `app_id` | int32 | Game identifier |
| `helpful` | int16 | Number of helpful votes **(Target)** |
| `funny` | int16 | Number of funny votes |
| `date` | datetime | Review timestamp |
| `is_recommended` | bool | Recommendation status |
| `hours` | float32 | Playtime in hours |
| `user_id` | int32 | User identifier |
| `review_id` | int32 | Unique review ID |

## 🧪 Methodology

### **Algorithm Implementation**

class OptimizedSGD:
    """Custom SGD implementation featuring:
    - Mini-batch processing with variable batch sizes
    - Gradient clipping for stability
    - Learning rate scheduling
    - Convergence monitoring
    """
Experimental Setup
Data Preprocessing: Normalization, feature selection

Model Training: 7 different batch configurations

Evaluation: MSE, MAE, training time metrics

Analysis: Comparative performance assessment

Batch Size Configurations
SGD Pure: batch=1 (stochastic sampling)

Mini-batch: batch=8, 32, 128 (balanced approach)

Large-batch: batch=512, 2048 (computationally efficient)

Batch GD: Full dataset (deterministic gradients)

📊 Results
Performance Summary
Batch Size	Training Time	Test MSE	Stability	Rating
1	597.02s	6.87e+20	❌ Diverged	Poor
8	76.96s	0.965	⚠️ Unstable	Fair
32	20.86s	0.689	✅ Stable	Good
128	8.11s	0.608	✅ Optimal	Excellent
512	3.50s	0.702	✅ Stable	Very Good
2048	2.62s	0.627	✅ Stable	Good
Full	4.03s	0.677	✅ Stable	Good

Key Findings
Optimal Batch Size: 128 provides the best balance

SGD Divergence: Pure SGD diverged with standard learning rate

Speed-Accuracy Trade-off: Clear inverse relationship

Memory Efficiency: Custom implementation handles large data efficiently

🚀 Installation
Prerequisites
Python 3.8 or higher

4GB+ RAM (8GB recommended for full dataset)

5GB+ disk space

Setup
bash
# Clone the repository
git clone https://github.com/yourusername/game-recommendations-sgd.git
cd game-recommendations-sgd

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
Dependencies
txt
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=0.24.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
tqdm>=4.62.0

💻 Usage
For Local Execution

# Run the main notebook
jupyter notebook notebooks/SGD_Game_Recommendations.ipynb

# Or execute as script
python src/main.py --batch_size 128 --epochs 30
For Kaggle Notebooks
python
# Dataset is automatically available at:
# /kaggle/input/recommendations/recommendations.csv

# The notebook handles:
# 1. Memory-efficient loading
# 2. Data preprocessing
# 3. Model training and evaluation
# 4. Result visualization

Command Line Options
python src/main.py \
    --batch_size 128 \
    --learning_rate 0.01 \
    --epochs 30 \
    --data_path /path/to/data.csv \
    --output_dir ./results

📁 Project Structure
text
game-recommendations-sgd/
│
├── notebooks/
│   ├── SGD_Game_Recommendations.ipynb      # Main analysis notebook
│   └── exploratory_analysis.ipynb          # Data exploration
│
├── src/
│   ├── __init__.py
│   ├── sgd_optimizer.py                    # Custom SGD implementation
│   ├── data_loader.py                      # Memory-efficient data loading
│   ├── preprocessing.py                    # Data preprocessing utilities
│   ├── visualization.py                    # Plotting and visualization
│   └── evaluation.py                       # Model evaluation metrics
│
├── data/
│   ├── raw/                                # Original dataset
│   │   └── recommendations.csv            # 1.88GB Steam data
│   └── processed/                          # Preprocessed data
│       ├── train_data.npy
│       └── test_data.npy
│
├── results/
│   ├── sgd_comparison.csv                  # Performance comparison
│   ├── best_model_params.json             # Optimal model parameters
│   ├── convergence_plots/                  # Training visualization
│   └── error_analysis/                     # Prediction error analysis
│
├── config/
│   └── parameters.yaml                    # Training configuration
│
├── tests/
│   ├── test_sgd_optimizer.py
│   └── test_data_loader.py
│
├── requirements.txt                       # Python dependencies
├── environment.yml                        # Conda environment
├── .gitignore
├── LICENSE                                # MIT License
└── README.md                              # This file

🔧 Technical Details

Core Algorithm
The project implements a custom SGD optimizer with the following features:

python
def train_step(self, X_batch, y_batch):
    """Single training step with gradient clipping"""
    # Forward pass
    predictions = X_batch @ self.weights + self.bias
    
    # Compute error
    errors = predictions - y_batch
    
    # Compute gradients
    dw = (2 / len(X_batch)) * X_batch.T @ errors
    db = (2 / len(X_batch)) * np.sum(errors)
    
    # Gradient clipping
    grad_norm = np.linalg.norm(dw)
    if grad_norm > self.max_grad_norm:
        dw = dw * (self.max_grad_norm / grad_norm)
    
    # Update parameters
    self.weights -= self.lr * dw
    self.bias -= self.lr * db
    
    return np.mean(errors ** 2)


Memory Optimization Strategies


Chunked Loading: Process data in manageable chunks

Data Type Optimization: Use appropriate dtypes (int16, float32)

Garbage Collection: Manual memory management

Sparse Operations: Avoid unnecessary matrix operations

Performance Metrics
MSE (Mean Squared Error): Primary optimization objective

MAE (Mean Absolute Error): Robust error measurement

R² Score: Model explanatory power

Training Time: Computational efficiency

Memory Usage: Resource utilization



📈 Findings & Insights


Empirical Discoveries

Batch Size Sweet Spot: Found at 128 samples per batch

Learning Rate Sensitivity: SGD requires careful tuning

Convergence Patterns: Different batch sizes show distinct convergence behaviors

Scalability: Large batches offer better hardware utilization

Practical Recommendations
# For production deployment
optimal_config = {
    'batch_size': 128,
    'learning_rate': 0.01,
    'epochs': 30,
    'gradient_clipping': True,
    'shuffle': True
}

# For rapid experimentation
fast_config = {
    'batch_size': 512,
    'learning_rate': 0.05,
    'epochs': 20
}

Visualization Examples

The notebook includes comprehensive visualizations:

Loss curves for different batch sizes

Error distribution histograms

Prediction scatter plots

Performance comparison bar charts


🤝 Contributing

We welcome contributions! Here's how you can help:

Ways to Contribute

Bug Reports: Open an issue with detailed reproduction steps

Feature Requests: Suggest new features or improvements

Code Contributions: Submit pull requests

Documentation: Improve documentation or add examples

Development Workflow
# 1. Fork the repository
# 2. Create a feature branch
git checkout -b feature/improvement

# 3. Make your changes
# 4. Run tests
python -m pytest tests/

# 5. Commit changes
git commit -m "Add new feature"

# 6. Push to branch
git push origin feature/improvement

# 7. Open a Pull Request
Coding Standards
Follow PEP 8 style guide

Add docstrings for all functions

Include unit tests for new features

Update documentation accordingly

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

text
MIT License

Copyright (c) 2024 Your Name

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
🙏 Acknowledgments
Steam for providing the game recommendations dataset

Kaggle for the platform and community

Open Source Community for invaluable tools and libraries

Machine Learning Researchers for foundational SGD algorithms

📚 References
Bottou, L. (2010). Large-Scale Machine Learning with Stochastic Gradient Descent

Ruder, S. (2016). An overview of gradient descent optimization algorithms

Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization

LeCun, Y., Bottou, L., Orr, G., & Müller, K. (2012). Efficient backprop

🔗 Related Projects
Large Scale Machine Learning
