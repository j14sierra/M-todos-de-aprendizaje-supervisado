# 🚍 Sistema de Transporte Inteligente

## 🤖 Modelo de Aprendizaje Supervisado (Árbol de Decisión)



## 🟢 Estado del Proyecto

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervisado-green)
![Status](https://img.shields.io/badge/Estado-Finalizado-success)

---

## 📌 Descripción

Este proyecto implementa un modelo de **aprendizaje supervisado** utilizando un **Árbol de Decisión**, con el objetivo de predecir si un usuario del sistema de transporte masivo utiliza el servicio en **hora pico**.

Se basa en el análisis de variables como edad, frecuencia de uso, ruta, tiempo de espera y método de pago.

---

## 🧠 Objetivo

Desarrollar un modelo predictivo que permita:

* 🔍 Identificar patrones de uso del transporte
* ⏱️ Predecir comportamiento en horas pico
* 📊 Mejorar la toma de decisiones operativas

---

## 📊 Dataset

El conjunto de datos contiene información simulada de usuarios:

| Variable      | Descripción               |
| ------------- | ------------------------- |
| edad          | Edad del usuario          |
| viajes_dia    | Frecuencia de uso         |
| ruta          | Tipo de ruta (A, B, C)    |
| tiempo_espera | Tiempo en minutos         |
| metodo_pago   | Tarjeta / Efectivo        |
| hora_pico     | Variable objetivo (0 o 1) |

---

## ⚙️ Tecnologías utilizadas

* 🐍 Python
* 📊 Pandas
* 🤖 Scikit-learn
* 📈 Matplotlib

---

## 🧪 Metodología

1. Carga del dataset
2. Preprocesamiento de datos
3. División en entrenamiento y prueba
4. Entrenamiento del modelo (Árbol de Decisión)
5. Evaluación del modelo
6. Visualización del árbol

---

## 🌳 Modelo de Árbol de Decisión

![Arbol](docs/arbol_decision.png)

El modelo permite interpretar fácilmente cómo se toman las decisiones para clasificar a los usuarios.

---

## 📈 Resultados

El modelo logra predecir correctamente el comportamiento de los usuarios en hora pico, demostrando la utilidad del aprendizaje supervisado en problemas reales.

---

## 🚀 Cómo ejecutar el proyecto

```bash id="run-proyecto"
# Clonar repositorio
git clone https://github.com/j14sierra/M-todos-de-aprendizaje-supervisado.git

# Entrar al proyecto
cd M-todos-de-aprendizaje-supervisado

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar modelo
python src/modelo_supervisado.py
```

---

## 📦 Requisitos

```txt id="requirements-proyecto"
pandas>=1.5.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
```

---

## 📁 Estructura del proyecto

```id="estructura-proyecto"
proyecto-supervisado/
│
├── data/
├── src/
├── docs/
├── README.md
└── requirements.txt
```

---

## 🎥 Video explicativo

👉 [Ver video del proyecto](https://tu-link-aqui.com)

---

## 📌 Conclusiones

El uso de modelos de aprendizaje supervisado permite construir sistemas predictivos eficientes que pueden mejorar significativamente la gestión del transporte masivo.

Este enfoque complementa el análisis realizado previamente con métodos no supervisados.

---

## 👥 Integrantes

* 👤 Johan Camilo Sierra


---

## 📚 Referencias

* Palma Méndez, J. T. (2008). *Inteligencia Artificial: métodos, técnicas y aplicaciones*. McGraw-Hill.

---

⭐ Si este proyecto te parece interesante, ¡no olvides darle una estrella en GitHub!
