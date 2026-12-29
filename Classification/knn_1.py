import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt


df = pd.read_csv("iris.csv")
print(df.head())
print(df.isna().sum())

df = df.drop_duplicates()

X = df.drop('species',axis=1)
y = df['species']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=3)

model.fit(X_train_std,y_train)
y_pred = model.predict(X_test_std)
y_prob = model.predict_proba(X_test_std)

print("Accuracy: ",accuracy_score(y_test,y_pred))
print("Classification_Report\n",classification_report(y_test,y_pred))
print("Confusion_Matrix\n",confusion_matrix(y_test,y_pred))
print("ROC_AUC: ",roc_auc_score(y_test,y_prob,multi_class='ovr',average='macro'))

error_rates = []
accuracy = []

k_values = range(1, 21)

for k in k_values:

    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_std, y_train)

    pred = model.predict(X_test_std)

    acc = accuracy_score(y_test,pred)

    accuracy.append(acc)
    error_rates.append(1-acc)

best_index = np.argmax(accuracy)
best_k = k_values[best_index]
print(f"Besk_k = {best_k} | Accuracy = {accuracy[best_index]:.4f} | Error Rate = {error_rates[best_index]:.4f}")


plt.figure(figsize=(10, 5))

plt.plot(k_values, accuracy, marker="o", linestyle = '--', color = 'purple', markerfacecolor = 'red')
plt.axvline(best_k, color='green', linestyle = '--', label = f'Best k = {best_k}, Error : {error_rates[best_index]:.4f}')

plt.xlabel("K Values")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy for Different K Values")

plt.xticks(range(1,21))
plt.legend()
plt.grid()
plt.show()

knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train_std,y_train)
y_pred_1 = knn.predict(X_test_std)
y_prob_1 = knn.predict_proba(X_test_std)

print("Accuracy: ",accuracy_score(y_test,y_pred_1))
print("Classification_Report\n",classification_report(y_test,y_pred_1))
print("Confusion_Matrix\n",confusion_matrix(y_test,y_pred_1))
print("ROC_AUC: ",roc_auc_score(y_test,y_prob_1,multi_class='ovr',average='macro'))