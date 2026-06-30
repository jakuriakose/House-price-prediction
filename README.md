# 🏠 House Price Prediction Using Machine Learning

## 📌 About
A machine learning model that predicts house sale prices 
based on various property features such as square footage, 
quality, garage, and basement details. Built independently 
as a personal practice project.

## 🛠️ Tools & Technologies
- Python
- Scikit-learn
- Pandas
- Random Forest Regressor

## 🔄 Process
1. Loaded 1460 house records with 81 features
2. Cleaned missing values based on logical reasoning:
   - Dropped columns with excessive missing data (PoolQC, Alley etc.)
   - Filled categorical missing values with "None" (e.g., no fireplace)
   - Filled numerical missing values with median/0 depending on context
3. Encoded 38 categorical columns using Label Encoding
4. Split data into 80% training, 20% testing
5. Trained a Random Forest Regressor model
6. Evaluated using MAE and MSE metrics

## 📊 Results
- **Mean Absolute Error (MAE):** $17,470.98
- **Mean Squared Error (MSE):** 799,986,555.81

## 🚀 How to Run
1. Clone the repository
2. Install dependencies:
   pip install -r requirements.txt
3. Add train.csv from Kaggle's House Prices dataset
4. Run the script:
   housing-price.py
