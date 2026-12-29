import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,roc_auc_score
import matplotlib.pyplot as plt

df = pd.read_csv("spambase.csv")
print(df.head())
print(df.isna().sum())

X = df.drop('spam',axis=1)
y = df['spam']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

error_rate = []
accuracy = []

k_value = range(1,21)

for k in k_value:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_std, y_train)

    pred = model.predict(X_test_std)
    acc = accuracy_score(y_test,pred)

    accuracy.append(acc)
    error_rate.append(1-acc)


best_index = np.argmax(accuracy)
best_k = k_value[best_index]
print(f"Best K= {best_k}, Error Rate= {error_rate[best_index]:.4f}")

knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train_std,y_train)
y_pred = knn.predict(X_test_std)
y_prob = knn.predict_proba(X_test_std)[:, 1]

print("Accuracy: ",accuracy_score(y_test,y_pred))
print("Roc_Auc: ",roc_auc_score(y_test,y_prob))
print("Classification Report\n",classification_report(y_test,y_pred))
print("Confusion Matrix\n",confusion_matrix(y_test,y_pred))


plt.figure(figsize=(10,5))
plt.plot(k_value,error_rate,marker="o",linestyle='--',color='purple',markerfacecolor='red')
plt.axvline(best_k,color="green",linestyle="--",label=f"Best K = {best_k}, Error Rate = {error_rate[best_index]:.4f}")

plt.xlabel('K values')
plt.ylabel("Error Rate")
plt.xticks(k_value)

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()