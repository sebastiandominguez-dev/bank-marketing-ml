# Predicción de contratación de depósitos bancarios

Proyecto de clasificación binaria con Bank Marketing de UCI. El objetivo es estimar si un cliente contratará un depósito a plazo a partir de datos de una campaña telefónica. El análisis compara cuánto se detecta de la clase minoritaria y cuántos contactos se sugieren al cambiar el umbral de decisión o ponderar la pérdida.

## Datos

Se utiliza `bank-full.csv`, la versión de 45.211 registros y 16 variables predictoras. La variable objetivo `y` indica si hubo contratación (`yes` o `no`). Hay 5.289 positivos (11,70 %) y 39.922 negativos. El archivo local de la práctica coincide con las 45.211 filas de UCI en el mismo orden. Su encabezado usa `deposit` para la variable objetivo y el cuaderno admite los dos nombres.

Para obtener los datos, descarga el archivo de UCI, extrae el ZIP interior `bank.zip` y coloca `bank-full.csv` junto a `bank_marketing_ml.ipynb`. El repositorio distribuye el análisis y cada usuario obtiene el CSV de la fuente. [Ficha oficial de Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank%2Bmarketing) · [Descarga oficial](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip).

**Referencia.** Moro, S., Rita, P. y Cortez, P. (2014). *Bank Marketing* [conjunto de datos]. UCI Machine Learning Repository. [DOI 10.24432/C5K306](https://doi.org/10.24432/C5K306) · [Licencia CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Metodología

1. Examinar el desbalance y retirar `duration`, que solo se conoce al terminar la llamada. Tras retirarla, conservar un registro por fila idéntica (16 filas redundantes retiradas).
2. Dividir los datos de forma estratificada en entrenamiento (31.636 registros), validación (6.779) y prueba (6.780) con proporciones de 70/15/15 y semilla 42. Ajustar el escalado y la codificación one-hot exclusivamente con entrenamiento.
3. Comparar una referencia mayoritaria con una red neuronal de dos capas ocultas en PyTorch. Evaluar el efecto de `pos_weight` y de la parada temprana por pérdida o precisión promedio (AP).
4. Comparar precisión, recall, F1, AP, ROC-AUC y matrices de confusión. Elegir en validación los umbrales que maximizan F1 o minimizan el costo hipotético de cinco unidades por falso negativo y una por falso positivo. Evaluar en prueba con la configuración ya fijada.

## Ejecución

El análisis utiliza Python, pandas, NumPy, scikit-learn, PyTorch, Matplotlib y Jupyter. La ejecución se verificó en Windows con Python 3.12.4 y PyTorch 2.8.0 en CPU.

Desde la raíz del repositorio, crea el entorno virtual e instala las dependencias con su intérprete. Estos comandos son para PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Abre [bank_marketing_ml.ipynb](bank_marketing_ml.ipynb) en VS Code con la extensión Jupyter o en un entorno Jupyter. Selecciona el intérprete de `.venv` como kernel y ejecuta todas las celdas con la raíz del repositorio como directorio de trabajo.

## Resultados verificados

Resultados sobre los 6.780 registros de prueba. Los umbrales ajustados y las configuraciones se eligieron previamente en validación.

| Configuración | Umbral | Exactitud | Precisión | Recall | F1 | AP | ROC-AUC | Costo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Referencia mayoritaria | — | 0,8829 | 0,0000 | 0,0000 | 0,0000 | 0,1171 | 0,5000 | 3.970 |
| MLP sin peso, parada por pérdida | 0,50 | 0,8917 | 0,5843 | 0,2620 | 0,3617 | 0,4231 | 0,7924 | 3.078 |
| MLP con peso, parada por pérdida | 0,50 | 0,7689 | 0,2905 | 0,6751 | 0,4062 | 0,4151 | 0,7889 | 2.599 |
| MLP con peso, parada por AP, elegido por F1 | 0,64 | 0,8718 | 0,4581 | 0,5164 | 0,4855 | 0,4148 | 0,7880 | 2.405 |
| MLP con peso, parada por AP, elegido por costo | 0,57 | 0,8543 | 0,4115 | 0,5680 | 0,4772 | 0,4148 | 0,7880 | 2.360 |

La referencia mayoritaria acertó el 88,29 % de los casos y pasó por alto todas las contrataciones. En validación, con parada por pérdida y umbral 0,50, la ponderación aumentó el recall del 25,60 % al 67,84 % y redujo la precisión del 62,65 % al 28,18 %. En prueba, la configuración elegida por costo detectó 451 de 794 contrataciones y sugirió 1.096 contactos.

## Limitaciones

- La partición aleatoria de registros históricos estima el rendimiento dentro de este conjunto. El desempeño en campañas futuras requeriría validación temporal.
- El CSV carece de un identificador de cliente para agrupar posibles contactos repetidos. El análisis controla coincidencias exactas de predictores, y queda abierta la posibilidad de que registros distintos pertenezcan al mismo cliente.
- La relación de costos 5:1 es un supuesto de la práctica. Las puntuaciones se usan para clasificar y su calibración no se evaluó.

## Procedencia académica

Adaptación de una práctica de Redes Neuronales, capítulo 4, sobre métricas de desempeño y clases desbalanceadas, en el itinerario de Gestión de Datos de Ingeniería en Ciencias de la Computación. Esta versión conserva el análisis de clasificación binaria y el reto de parada temprana por AP. El enunciado original y el ejercicio independiente de métricas de regresión se conservan en el cuaderno académico local.
