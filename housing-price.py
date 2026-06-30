import pandas as pd

data = pd.read_csv("train.csv")
print(data.head())
print(data.shape)
print(data.info())
print(data.isnull().sum().sort_values(ascending=False))
data = data.drop(['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'MasVnrType'], axis=1)
print(data.shape)
print(data.isnull().sum().sort_values(ascending=False))
data['LotFrontage'] = data['LotFrontage'].fillna(data['LotFrontage'].median())
data['FireplaceQu'] = data['FireplaceQu'].fillna('None')
data['GarageType'] = data['GarageType'].fillna('None')
data['GarageYrBlt'] = data['GarageYrBlt'].fillna(0)
data['GarageFinish'] = data['GarageFinish'].fillna('None')
print(data.isnull().sum().sort_values(ascending=False))
data['GarageQual'] = data['GarageQual'].fillna('None')
data['GarageCond'] = data['GarageCond'].fillna('None')
data['BsmtFinType2'] = data['BsmtFinType2'].fillna('None')
data['BsmtExposure'] = data['BsmtExposure'].fillna('None')
data['BsmtFinType1'] = data['BsmtFinType1'].fillna('None')
print(data.isnull().sum().sort_values(ascending=False))
data['BsmtCond'] = data['BsmtCond'].fillna('None')
data['BsmtQual'] = data['BsmtQual'].fillna('None')
data['MasVnrArea'] = data['MasVnrArea'].fillna(0)
data['Electrical'] = data['Electrical'].fillna(data['Electrical'].mode()[0])
print(data.isnull().sum().sort_values(ascending=False)) 
print(data.dtypes.value_counts())

from sklearn import preprocessing
label_encoder=preprocessing.LabelEncoder()

object_columns = data.select_dtypes(include='object').columns
for col in object_columns:
    data[col]= label_encoder.fit_transform(data[col])

print(data.dtypes.value_counts())

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics   import mean_absolute_error

X=data.drop(['SalePrice', 'Id'], axis=1)
y=data['SalePrice']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model=RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions =   model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print("Mean squared Error:", mae)
