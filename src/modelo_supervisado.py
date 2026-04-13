# ============================================
# PROYECTO: Aprendizaje Supervisado - Transporte
# Modelo: Árbol de Decisión
# ============================================

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# ============================================
# 1. CONFIGURACIÓN
# ============================================

RUTA_DATA = 'data/transporte_supervisado.csv'
CARPETA_SALIDA = 'docs'

os.makedirs(CARPETA_SALIDA, exist_ok=True)

# ============================================
# 2. CARGA DE DATOS
# ============================================

data = pd.read_csv(RUTA_DATA)

print("\n📊 Información del dataset:")
print(data.info())

# ============================================
# 3. PREPROCESAMIENTO
# ============================================

data['metodo_pago'] = data['metodo_pago'].map({'tarjeta': 1, 'efectivo': 0})
data['ruta'] = data['ruta'].map({'A': 0, 'B': 1, 'C': 2})

X = data[['edad', 'viajes_dia', 'ruta', 'tiempo_espera', 'metodo_pago']]
y = data['hora_pico']

# ============================================
# 4. DIVISIÓN DE DATOS
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================
# 5. MODELO
# ============================================

modelo = DecisionTreeClassifier(
    max_depth=4,          # Controla sobreajuste
    min_samples_split=4,  # Mejora generalización
    random_state=42
)

modelo.fit(X_train, y_train)

# ============================================
# 6. VALIDACIÓN CRUZADA
# ============================================

cv_scores = cross_val_score(modelo, X, y, cv=5)

print("\n🔁 Validación cruzada (5 folds):")
print("Scores:", cv_scores)
print("Promedio:", cv_scores.mean())

# ============================================
# 7. PREDICCIÓN
# ============================================

y_pred = modelo.predict(X_test)

# ============================================
# 8. EVALUACIÓN
# ============================================

accuracy = accuracy_score(y_test, y_pred)

print("\n🎯 Exactitud:", accuracy)
print("\n📄 Reporte de clasificación:\n", classification_report(y_test, y_pred))

# ============================================
# 9. MATRIZ DE CONFUSIÓN
# ============================================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.title("Matriz de Confusión")
plt.savefig(f"{CARPETA_SALIDA}/matriz_confusion.png")
plt.close()

# ============================================
# 10. IMPORTANCIA DE VARIABLES
# ============================================

importancia = pd.Series(modelo.feature_importances_, index=X.columns)
importancia.sort_values().plot(kind='barh')

plt.title("Importancia de Variables")
plt.xlabel("Importancia")
plt.savefig(f"{CARPETA_SALIDA}/importancia_variables.png")
plt.close()

# ============================================
# 11. VISUALIZACIÓN DEL ÁRBOL
# ============================================

plt.figure(figsize=(14,7))
plot_tree(
    modelo,
    feature_names=X.columns,
    class_names=["No Hora Pico", "Hora Pico"],
    filled=True
)

plt.title("Árbol de Decisión")
plt.savefig(f"{CARPETA_SALIDA}/arbol_decision.png")
plt.close()

# ============================================
# 12. GUARDAR RESULTADOS
# ============================================

with open(f"{CARPETA_SALIDA}/resultados.txt", "w") as f:
    f.write(f"Exactitud: {accuracy}\n")
    f.write(f"Validación cruzada promedio: {cv_scores.mean()}\n")
    f.write("\nReporte de clasificación:\n")
    f.write(classification_report(y_test, y_pred))

print("\n✅ Proceso finalizado correctamente.")
print(f"📁 Resultados guardados en carpeta: {CARPETA_SALIDA}")

from sklearn.metrics import roc_curve, auc

y_prob = modelo.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC')
plt.legend()

plt.savefig(f"{CARPETA_SALIDA}/roc_curve.png")
plt.close()

from sklearn.metrics import precision_recall_curve

precision, recall, _ = precision_recall_curve(y_test, y_prob)

plt.figure()
plt.plot(recall, precision)
plt.xlabel('Recall')
plt.ylabel('Precisión')
plt.title('Curva Precision-Recall')

plt.savefig(f"{CARPETA_SALIDA}/precision_recall.png")
plt.close()


plt.figure()

for clase in [0, 1]:
    subset = data[data['hora_pico'] == clase]
    plt.hist(subset['viajes_dia'], alpha=0.5, label=f'Clase {clase}')

plt.xlabel('Viajes por día')
plt.ylabel('Frecuencia')
plt.title('Distribución por clase')
plt.legend()

plt.savefig(f"{CARPETA_SALIDA}/histograma_clases.png")
plt.close()

import seaborn as sns

sns.pairplot(data, hue='hora_pico')
plt.savefig(f"{CARPETA_SALIDA}/pairplot.png")
plt.close()