
ecommerce-delay-prefect/
├── data/
│   ├── raw/                 # Train.csv from Kaggle
│   └── processed/           # Preprocessed & encoded parquet files
├── outputs/
│   └── charts/              # Univariate & bivariate PNG visualizations
├── pipeline.py              # Sections 1.2, 1.3, 1.4 Prefect flow & tasks
└── requirements.txt

**requirements.txt**
prefect>=3.0.0
pandas>=2.1.0
numpy>=1.26.0
scikit-learn>=1.4.0
scipy>=1.11.0
matplotlib>=3.8.0
seaborn>=0.13.0
pyarrow>=15.0.0
kagglehub>=0.2.0
