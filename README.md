# Heart Disease Prediction System

A machine learning project for predicting heart disease using clinical data.

## Project Overview

This project aims to predict the risk of heart disease based on various clinical and demographic factors. The system uses data preprocessing techniques to handle missing values and prepare the dataset for machine learning model training.

## Dataset

The dataset is located in `dataset/data.csv` and contains the following features:
- Demographic information (age, sex, education)
- Behavioral factors (smoking, cigarettes per day)
- Medical history (blood pressure medication, stroke, hypertension, diabetes)
- Clinical measurements (total cholesterol, BMI, heart rate, glucose)
- Target variable (heart disease risk)

## Data Preprocessing

The following preprocessing steps are performed:

1. **Remove irrelevant features**: The `education` column is dropped as it may not be relevant for heart disease prediction
2. **Handle missing values**:
   - Binary columns (`male`, `currentSmoker`, `prevalentStroke`, `prevalentHyp`, `diabetes`) are filled with the mode value
   - Numeric columns (`cigsPerDay`, `BPMeds`, `totChol`, `BMI`, `heartRate`, `glucose`) are filled with the median value
3. **Handle class imbalance**: The target variable `TenYearCHD` has imbalanced classes (3596 vs 644). Upsampling is performed on the minority class using `sklearn.utils.resample` to create a balanced dataset with equal samples for both classes

## Model Training

### Feature Engineering
- Split data into training and test sets (80-20 split)
- Scale features using `StandardScaler` for better model performance

### Model
- **Random Forest Classifier** is used for prediction
- Trained on the balanced dataset with scaled features

### Model Performance
- **Accuracy**: 97.15%
- **Precision**: 0.95 (class 0), 0.99 (class 1)
- **Recall**: 0.99 (class 0), 0.95 (class 1)
- **F1-Score**: 0.97 for both classes

## Getting Started

### Prerequisites

- Python 3.x
- pandas
- scikit-learn
- Jupyter Notebook

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Sobanamjad/heart-disease-prediction-system-machine-learning.git
```

2. Navigate to the project directory:
```bash
cd heart-disease-prediction-system
```

3. Install required dependencies:
```bash
pip install pandas scikit-learn jupyter
```

### Usage

Open the Jupyter notebook to explore and run the analysis:

```bash
jupyter notebook heart-disease-prediction-system.ipynb
```

## Project Structure

```
heart-disease-prediction-system/
├── dataset/
│   └── data.csv                    # Raw dataset
├── heart-disease-prediction-system.ipynb  # Jupyter notebook with analysis
├── Project Requirement Document.docx     # Project requirements
└── README.md                       # This file
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.
