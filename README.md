# CaloryQuest - Calorie Prediction Model

A machine learning project that predicts calorie burn based on various physical and physiological features using LightGBM regression.

## Project Overview

This project builds a predictive model to estimate calorie expenditure during physical activities. The model uses features such as height, weight, heart rate, body temperature, and other factors to make accurate predictions.

## Features

- **Data Preprocessing**: Handles outliers using IQR method
- **Feature Engineering**: Combines numerical and categorical features
- **Model**: LightGBM Regressor with optimized hyperparameters
- **Evaluation**: Uses RMSLE (Root Mean Squared Logarithmic Error) metric
- **Pipeline**: Implements sklearn pipeline for preprocessing and modeling

## Dataset

The project uses three CSV files:
- `train (1).csv` - Training data with features and target (Calories)
- `test.csv` - Test data for predictions
- `submission.csv` - Generated predictions file

### Key Features
- **Numerical**: Height, Weight, Heart_Rate, Body_Temp
- **Categorical**: Gender and other categorical variables
- **Target**: Calories burned

## Installation

### Requirements

```bash
pip install numpy pandas seaborn matplotlib scikit-learn lightgbm
```

### Dependencies
- numpy
- pandas
- seaborn
- matplotlib
- scikit-learn
- lightgbm

## Usage

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/CaloryQuest.git
   cd CaloryQuest
   ```

2. **Run the Jupyter Notebook**
   ```bash
   jupyter notebook calory.ipynb
   ```

3. **Or execute cells sequentially** to:
   - Load and explore data
   - Preprocess and handle outliers
   - Train the model
   - Generate predictions

## Model Architecture

The project uses a pipeline with the following components:

1. **Preprocessing**
   - StandardScaler for numerical features
   - OneHotEncoder for categorical features

2. **Model: LightGBM Regressor**
   - Objective: regression
   - Metric: RMSE
   - n_estimators: 1000
   - learning_rate: 0.03
   - num_leaves: 31
   - subsample: 0.8
   - colsample_bytree: 0.8

## Outlier Handling

Outliers are detected and handled using the IQR (Interquartile Range) method for the following features:
- Height
- Weight
- Heart_Rate
- Body_Temp

Outliers are clipped to the boundaries defined by Q1 - 1.5×IQR and Q3 + 1.5×IQR.

## Results

The model is evaluated using RMSLE (Root Mean Squared Logarithmic Error) on a validation set with an 80-20 train-validation split.

Predictions are post-processed to ensure non-negative calorie values using `np.maximum(y_pred, 0)`.

## Project Structure

```
CaloryQuest/
│
├── calory.ipynb          # Main Jupyter notebook
├── train (1).csv         # Training dataset
├── test.csv              # Test dataset
├── submission.csv        # Model predictions
└── README.md             # Project documentation
```

## Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## License

This project is open source and available under the MIT License.

## Author

Created for the CaloryQuest prediction challenge.

## Acknowledgments

- LightGBM library for efficient gradient boosting
- scikit-learn for preprocessing and evaluation utilities
