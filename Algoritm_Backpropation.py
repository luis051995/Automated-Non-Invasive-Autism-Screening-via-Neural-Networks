import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, classification_report, accuracy_score

# 1. Cargar CSV
csv_path = "datos_autismo_no_invasivo.csv"
df = pd.read_csv(csv_path)

# 2. Limpieza de columnas no numéricas
if "Género" in df.columns:
    df["Género"] = df["Género"].str.strip().map({"M": 1, "F": 0})

# Convertir otras columnas no numéricas a dummies
non_numeric_cols = df.select_dtypes(include=['object']).columns
if len(non_numeric_cols) > 0:
    df = pd.get_dummies(df, columns=non_numeric_cols, drop_first=True)

# 3. Separar variables y etiqueta
X = df.drop(columns=["Diagnostico", "ID"], errors='ignore')
y = df["Diagnostico"]

# 4. Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. División train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# 6. MLP con warm_start=True para registrar precisión por iteración
mlp = MLPClassifier(hidden_layer_sizes=(64, 64), activation='relu', solver='adam',
                    max_iter=1, warm_start=True, random_state=42, tol=1e-4)

n_iter = 500
train_acc_list = []
test_acc_list = []
loss_list = []

for i in range(n_iter):
    mlp.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, mlp.predict(X_train))
    test_acc = accuracy_score(y_test, mlp.predict(X_test))
    train_acc_list.append(train_acc)
    test_acc_list.append(test_acc)
    loss_list.append(mlp.loss_)

# 7. Graficar loss vs iteraciones
plt.figure()
plt.plot(loss_list, label='Loss (Entrenamiento)', color='red')
plt.xlabel('Iteraciones')
plt.ylabel('Error (Loss)')
plt.title('Error de Entrenamiento vs Iteraciones')
plt.legend()
plt.show()

# 8. Graficar precisión vs iteraciones
plt.figure()
plt.plot(train_acc_list, label='Precisión Entrenamiento', color='blue')
plt.plot(test_acc_list, label='Precisión Prueba', color='green')
plt.xlabel('Iteraciones')
plt.ylabel('Precisión')
plt.title('Precisión vs Iteraciones')
plt.legend()
plt.show()

# 9. Predicciones finales
y_pred = mlp.predict(X_test)
y_prob = mlp.predict_proba(X_test)[:, 1]

# 10. Precisión final
print(f"Precisión final en entrenamiento: {train_acc_list[-1]:.2f}")
print(f"Precisión final en prueba: {test_acc_list[-1]:.2f}")

# 11. Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=mlp.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Matriz de Confusión")
plt.show()

# 12. Matriz de correlación
plt.figure(figsize=(10, 8))
sns.heatmap(df.drop(columns=["ID"], errors='ignore').corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Matriz de Correlación")
plt.show()

# 13. Curva ROC
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC')
plt.legend(loc="lower right")
plt.show()

# 14. Reporte de clasificación
report = classification_report(y_test, y_pred)
print(report)
