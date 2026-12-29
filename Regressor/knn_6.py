import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

df = pd.read_csv("Medical_Insurance.csv")

print(df.head())
print(df.isna().sum())

df = df.drop_duplicates()

df = pd.get_dummies(df, columns=['sex', 'region','smoker'], dtype=int)

X = df.drop('charges', axis=1)
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

model = KNeighborsRegressor(n_neighbors=1)

model.fit(X_train_std, y_train)

y_pred = model.predict(X_test_std)

print("MSE:", mean_squared_error(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

k_value = range(1,31)
rmse_list = []

for k in k_value:
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_train_std,y_train)
    pred = knn.predict(X_test_std)

    rmse = np.sqrt(mean_squared_error(y_test,pred))
    rmse_list.append(rmse)

best_k = k_value[np.argmin(rmse_list)]
best_rmse = min(rmse_list)
print(f"\nOptimal K = {best_k} with lowest RMSE = {best_rmse:.2f}")

plt.figure(figsize=(6,6))
plt.plot(k_value,rmse_list,marker='o',linestyle='--',color='purple',linewidth=2)
plt.axvline(best_k,color='red',linestyle='--',label = f'Best k = {best_k}')

plt.title("Finding Optimal K")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Root Mean Squared Error (RMSE)")
plt.xticks(k_value)
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

model_1 = KNeighborsRegressor(n_neighbors=best_k)
model_1.fit(X_train_std,y_train)
y_pred_1 = model_1.predict(X_test_std)

print("MSE:", mean_squared_error(y_test, y_pred_1))
print("MAE:", mean_absolute_error(y_test, y_pred_1))
print("R2 Score:", r2_score(y_test, y_pred_1))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_1)))