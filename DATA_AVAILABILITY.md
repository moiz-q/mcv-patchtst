# Data Availability Statement

## Dataset Information

### UCI Individual Household Electric Power Consumption Dataset

The dataset used and analyzed during the current study is publicly available from the UCI Machine Learning Repository.

**Repository**: UCI Machine Learning Repository  
**URL**: https://archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption  
**DOI**: 10.24432/C58K54  
**License**: Creative Commons Attribution 4.0 International (CC BY 4.0)

**Citation**:
```
Hebrail, G., & Berard, A. (2012). Individual household electric power consumption Data Set. 
UCI Machine Learning Repository. https://doi.org/10.24432/C58K54
```

---

## Dataset Characteristics

### Temporal Coverage
- **Start Date**: December 16, 2006
- **End Date**: November 26, 2010
- **Duration**: 47 months (approximately 4 years)
- **Sampling Rate**: 1-minute intervals
- **Total Measurements**: 2,075,259 records

### Variables (7 Features)

1. **Global_active_power**: Household global minute-averaged active power (kilowatts)
2. **Global_reactive_power**: Household global minute-averaged reactive power (kilowatts)
3. **Voltage**: Minute-averaged voltage (volts)
4. **Global_intensity**: Household global minute-averaged current intensity (amperes)
5. **Sub_metering_1**: Energy sub-metering No. 1 (watt-hours) - Kitchen appliances
6. **Sub_metering_2**: Energy sub-metering No. 2 (watt-hours) - Laundry room appliances
7. **Sub_metering_3**: Energy sub-metering No. 3 (watt-hours) - Water heater and air conditioner

### Data Quality
- **Missing Values**: ~1.25% (25,979 records)
- **Completeness**: 98.75%
- **Location**: Single-family house in Sceaux, France (Paris region)
- **File Format**: CSV (comma-separated values)
- **File Size**: ~127 MB (uncompressed), ~20 MB (compressed)

---

## Data Access

### Direct Download

The dataset can be downloaded directly from the UCI Machine Learning Repository:

```bash
# Using wget
wget https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip

# Using curl
curl -O https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip

# Unzip
unzip household_power_consumption.zip
```

### Automated Download Script

We provide an automated download script in this repository:

```bash
python scripts/download_data.py
```

This script will:
1. Download the dataset from UCI repository
2. Verify file integrity
3. Extract the data
4. Cache it in the `data_cache/` directory
5. Perform initial validation

---

## Data Preprocessing

### Preprocessing Pipeline

All preprocessing steps are fully documented and reproducible using the provided code:

**Location**: `mcv_patchtst/data/preprocessor.py`

**Steps**:
1. **DateTime Parsing**: Combine Date and Time columns into datetime index
2. **Numeric Conversion**: Convert string values to numeric with error handling
3. **Missing Value Imputation**: 
   - Forward fill for short gaps (<5 minutes)
   - Linear interpolation for longer gaps
4. **Outlier Detection and Clipping**: IQR-based method (Q1 - 1.5×IQR, Q3 + 1.5×IQR)
5. **Normalization**: Min-max scaling per variable to [0, 1] range
6. **Multi-Resolution Resampling**:
   - Minutely: Original 1-minute data
   - Hourly: Mean aggregation over 1-hour windows
   - Daily: Mean aggregation over 1-day windows
   - Weekly: Mean aggregation over 1-week windows

### Normalization Statistics

Normalization statistics for each variable are saved and available:

**Location**: `checkpoints/*/normalization_stats.json`

Example format:
```json
{
  "Global_active_power": {
    "mean": 1.091615,
    "std": 1.057294,
    "min": 0.076,
    "max": 11.122
  },
  ...
}
```

### Data Splits

**Temporal Split Strategy** (no data leakage):
- **Training Set**: 60% (chronological first portion)
- **Validation Set**: 20% (middle portion)
- **Test Set**: 20% (chronological last portion)

**Rationale**: Temporal splitting ensures realistic evaluation where the model predicts future values based on past observations only.

---

## Processed Data Availability

### Preprocessed Datasets

Due to the straightforward preprocessing pipeline and to ensure reproducibility, we do not distribute preprocessed data. Instead:

1. **Raw data** is downloaded from UCI repository (publicly available)
2. **Preprocessing scripts** are provided in this repository
3. **Exact preprocessing steps** are documented and deterministic
4. **Normalization statistics** are saved with model checkpoints

This approach ensures:
- Full transparency of data processing
- Reproducibility of results
- Compliance with UCI dataset license
- No distribution of derivative datasets

### Generating Preprocessed Data

To generate the exact preprocessed data used in our experiments:

```bash
# Download raw data
python scripts/download_data.py

# Preprocess for all resolutions
python -c "
from mcv_patchtst.data.preprocessor import DataPreprocessor

for resolution in ['minutely', 'hourly', 'daily', 'weekly']:
    preprocessor = DataPreprocessor(
        data_path='data_cache/household_power_consumption.txt',
        resolution=resolution
    )
    train_df, val_df, test_df, norm_stats = preprocessor.preprocess()
    print(f'{resolution}: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}')
"
```

---

## Model Checkpoints and Results

### Trained Model Checkpoints

Trained model checkpoints are available for download from external repositories due to file size:

**Zenodo Repository**: [DOI: 10.5281/zenodo.XXXXXXX](https://zenodo.org/record/XXXXXXX)  
**Google Drive**: [Download Link](https://drive.google.com/drive/folders/XXXXXXXXX)

**Available Checkpoints**:
- MCV-PatchTST (minutely, hourly, daily, weekly)
- Vanilla PatchTST (all resolutions)
- LSTM baseline (all resolutions)
- Ablation study variants (hourly resolution)

**Total Size**: ~500 MB (all checkpoints)

### Checkpoint Contents

Each checkpoint directory contains:
- `best_model.pt`: Trained model weights
- `config.yaml`: Training configuration
- `normalization_stats.json`: Normalization statistics
- `training_history.json`: Training curves and metrics
- `results.json`: Evaluation results

### Requesting Checkpoints

If external hosting is unavailable, checkpoints are available from the corresponding author upon reasonable request:

**Contact**: your.email@domain.com  
**Expected Response Time**: Within 48 hours

---

## Experimental Results

### Results Data

All experimental results are included in this repository:

**Location**: `results/`

**Files**:
- `ablation_results.json`: Complete ablation study results
- `baseline_comparisons.json`: Baseline model comparisons
- `multi_resolution_results.json`: Results across all temporal resolutions
- `statistical_tests.csv`: Statistical significance tests
- `training_curves/`: Training and validation curves (PNG/PDF)

### Reproducing Results

All results can be reproduced using the provided code:

```bash
# Train all models
python mcv_patchtst/train_all_models.py

# Run ablation study
python -m mcv_patchtst.ablation --config mcv_patchtst/configs/hourly.yaml

# Evaluate and generate results
python -m mcv_patchtst.evaluate --config mcv_patchtst/configs/hourly.yaml \
    --checkpoint checkpoints/mcv_patchtst_hourly/best_model.pt \
    --include-baselines --normalized
```

**Expected Computation Time**:
- Full training (all models, all resolutions): ~12 hours (GPU)
- Ablation study: ~3 hours (GPU)
- Evaluation: ~5 minutes (GPU)

---

## Source Code Availability

### Repository

All source code is publicly available in this repository:

**GitHub**: https://github.com/yourusername/mcv-patchtst  
**License**: MIT License

### Code Structure

- **Models**: `mcv_patchtst/models/`
- **Data Processing**: `mcv_patchtst/data/`
- **Training**: `mcv_patchtst/training/`
- **Evaluation**: `mcv_patchtst/evaluation/`
- **Tests**: `mcv_patchtst/tests/` (95% coverage)
- **Scripts**: `scripts/`

### Dependencies

All dependencies are specified in `requirements.txt` with exact versions:

```bash
pip install -r requirements.txt
```

**Key Dependencies**:
- PyTorch 2.0.0+
- NumPy 1.24.0+
- Pandas 2.0.0+
- PyYAML 6.0+
- scikit-learn 1.3.0+

---

## Ethical Considerations

### Data Privacy

- The UCI dataset is **anonymized** and contains no personally identifiable information
- Data represents a **single household** with no identifying details
- Dataset is **publicly available** under CC BY 4.0 license
- No additional privacy concerns beyond those of the original dataset

### Data Usage Rights

- **Original Dataset**: CC BY 4.0 (attribution required)
- **Our Code**: MIT License (permissive use)
- **Our Results**: Available for academic and commercial use with citation

### Potential Concerns

While the dataset is anonymized, energy consumption patterns could theoretically reveal:
- Occupancy patterns
- Lifestyle information
- Appliance usage

However, these concerns are mitigated by:
- Data is already publicly available for 10+ years
- Single household (no population-level privacy issues)
- No cross-referencing with other datasets in our work

---

## Data Availability Summary

✅ **Raw Dataset**: Publicly available from UCI Machine Learning Repository  
✅ **Preprocessing Code**: Included in this repository  
✅ **Normalization Statistics**: Saved with model checkpoints  
✅ **Model Checkpoints**: Available via Zenodo/Google Drive or upon request  
✅ **Experimental Results**: Included in this repository  
✅ **Source Code**: Publicly available on GitHub  
✅ **Documentation**: Comprehensive documentation provided  
✅ **Reproducibility**: Full reproduction instructions included  

---

## Contact for Data Access

For any questions regarding data access or to request model checkpoints:

**Corresponding Author**: Your Name  
**Email**: your.email@domain.com  
**Institution**: Your University  
**Expected Response Time**: Within 48 hours

---

## References

1. Hebrail, G., & Berard, A. (2012). Individual household electric power consumption Data Set. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54

2. Dua, D., & Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine, School of Information and Computer Sciences. http://archive.ics.uci.edu/ml

---

**Last Updated**: January 2025  
**Version**: 1.0
