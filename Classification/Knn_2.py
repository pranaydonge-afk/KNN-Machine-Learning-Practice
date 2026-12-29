import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt

df = pd.read_csv("Raisin_KNN.csv")
print(df.head())
print(df.isna().sum())

df = df.drop_duplicates()

df['Class'] = df['Class'].map({'Kecimen' : 1, 'Besni' : 0})

X = df.drop('Class',axis=1)
y = df['Class']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=2)

model.fit(X_train_std,y_train)
y_pred = model.predict(X_test_std)
y_prob = model.predict_proba(X_test_std)[:, 1]

print("Accuracy: ",accuracy_score(y_test,y_pred))
print("Roc_Auc: ",roc_auc_score(y_test,y_prob))
print("Classification_report\n", classification_report(y_test,y_pred))
print("Confusion Matrix\n",confusion_matrix(y_test,y_pred))

error_rate = []
accuracy = []

k_value = range(1,31)

for k in k_value:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_std, y_train)

    pred = model.predict(X_test_std)
    acc = accuracy_score(y_test,pred)

    accuracy.append(acc)
    error_rate.append(1-acc)

best_index = np.argmax(accuracy)
best_k = k_value[best_index]
print(f"Besk_k = {best_k} | Accuracy = {accuracy[best_index]:.4f} | Error Rate = {error_rate[best_index]:.4f}")


knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train_std,y_train)
y_pred_1 = knn.predict(X_test_std)
y_prob_1 = knn.predict_proba(X_test_std)[:, 1]

print("Accuracy: ",accuracy_score(y_test,y_pred_1))
print("Roc_Auc: ",roc_auc_score(y_test,y_prob_1))
print("Classification_report\n", classification_report(y_test,y_pred_1))
print("Confusion Matrix\n",confusion_matrix(y_test,y_pred_1))

plt.figure(figsize=(10,5))

plt.plot(k_value,accuracy,marker='o',linestyle = '--', color = 'purple', markerfacecolor = 'red')
plt.axvline(best_k,color='green',linestyle='--',label=f"Best K = {best_k}, Error Rate = {error_rate[best_index]:.4f}")

plt.xlabel("K Values")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy for Different K Values")

plt.xticks(range(1,31))
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()