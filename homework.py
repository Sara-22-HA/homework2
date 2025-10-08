import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from math import sqrt
import os, urllib.request

url = 'https://raw.githubusercontent.com/alexeygrigorev/datasets/master/car_fuel_efficiency.csv'
if not os.path.exists('car_fuel_efficiency.csv'):
    urllib.request.urlretrieve(url, 'car_fuel_efficiency.csv')

df = pd.read_csv('car_fuel_efficiency.csv')
cols = ['engine_displacement', 'horsepower', 'vehicle_weight', 'model_year', 'fuel_efficiency_mpg']
df = df[cols]

# Q1
missing = df.isnull().sum()
q1 = missing.idxmax()

# Q2
q2 = int(df['horsepower'].median())

df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=42)

features = ['engine_displacement', 'horsepower', 'vehicle_weight', 'model_year']
target = 'fuel_efficiency_mpg'

# Q3 fillna 0 vs mean
df_train_0 = df_train.copy()
df_val_0 = df_val.copy()
df_train_0['horsepower'] = df_train_0['horsepower'].fillna(0)
df_val_0['horsepower'] = df_val_0['horsepower'].fillna(0)

X_train_0 = df_train_0[features]
y_train = df_train_0[target]
X_val_0 = df_val_0[features]
y_val = df_val_0[target]

model_0 = LinearRegression()
model_0.fit(X_train_0, y_train)
rmse_0 = sqrt(mean_squared_error(y_val, model_0.predict(X_val_0)))

mean_hp = df_train['horsepower'].mean()
df_train_mean = df_train.copy()
df_val_mean = df_val.copy()
df_train_mean['horsepower'] = df_train_mean['horsepower'].fillna(mean_hp)
df_val_mean['horsepower'] = df_val_mean['horsepower'].fillna(mean_hp)

X_train_mean = df_train_mean[features]
X_val_mean = df_val_mean[features]

model_mean = LinearRegression()
model_mean.fit(X_train_mean, y_train)
rmse_mean = sqrt(mean_squared_error(y_val, model_mean.predict(X_val_mean)))

q3 = "with mean" if rmse_mean < rmse_0 else "with 0"

# Q4 Ridge
best_r = 0
best_rmse = float('inf')
for r in [0,0.01,0.1,1,5,10,100]:
    model = Ridge(alpha=r)
    model.fit(X_train_0, y_train)
    rmse = sqrt(mean_squared_error(y_val, model.predict(X_val_0)))
    if rmse < best_rmse:
        best_rmse = rmse
        best_r = r
q4 = best_r

# Q5 different seeds
scores = []
for seed in range(10):
    df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=seed)
    df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=seed)
    df_train['horsepower'] = df_train['horsepower'].fillna(0)
    df_val['horsepower'] = df_val['horsepower'].fillna(0)

    X_train = df_train[features]
    y_train = df_train[target]
    X_val = df_val[features]
    y_val = df_val[target]

    model = LinearRegression()
    model.fit(X_train, y_train)
    rmse = sqrt(mean_squared_error(y_val, model.predict(X_val)))
    scores.append(rmse)
q5 = round(np.std(scores),3)

# Q6 final model
df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=9)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=9)
df_full_train = pd.concat([df_train, df_val])

df_full_train['horsepower'] = df_full_train['horsepower'].fillna(0)
df_test['horsepower'] = df_test['horsepower'].fillna(0)

X_full_train = df_full_train[features]
y_full_train = df_full_train[target]
X_test = df_test[features]
y_test = df_test[target]

model = Ridge(alpha=0.001)
model.fit(X_full_train, y_full_train)
q6 = round(sqrt(mean_squared_error(y_test, model.predict(X_test))),2)

# Print all answers
print("Q1 →", q1)
print("Q2 →", q2)
print("Q3 →", q3)
print("Q4 →", q4)
print("Q5 →", q5)
print("Q6 →", q6)
