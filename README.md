# Financial Analytics ML
### Análisis financiero avanzado con Machine Learning sobre el Plan General Contable español

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-FF6F00?logo=tensorflow)](https://tensorflow.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-189AB4)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## ¿Qué hace este proyecto?

Toma los **estados financieros mensuales de una empresa** (balance y cuenta de resultados según el PGC español) y aplica un pipeline completo de Machine Learning para extraer inteligencia financiera accionable:

| Objetivo | Técnica | Output |
|---|---|---|
| Situación financiera mensual | 27 ratios PGC | Dashboard de ratios con umbrales |
| Predicción de variables clave | Prophet + ARIMA | Forecast 6 meses con bandas de confianza |
| Detección de meses atípicos | Isolation Forest + Autoencoder | Score de anomalía + heatmap de causas |
| Segmentación de períodos | K-Means + UMAP | Clusters financieros con perfil ejecutivo |
| Score de salud financiera | XGBoost + Random Forest | Score 0-100 calibrado vs quiebras reales |

---

## Estructura del proyecto

```
financial-analytics-ml/
│
├── Analisis_Financiero_MFA_1_2.ipynb   ← Notebook principal (108 celdas)
├── datos_empresa_ejemplo.csv           ← CSV sintético para pruebas
├── requirements.txt
├── .gitignore
└── README.md
```

El notebook es un único fichero con 5 secciones diferenciadas:

```
SECCIÓN 1 — Ratios PGC          (celdas  1-15)
SECCIÓN 2 — Forecasting          (celdas 16-34)
SECCIÓN 3 — Anomalías            (celdas 35-57)
SECCIÓN 4 — Clustering           (celdas 58-80)
SECCIÓN 5 — Scoring de quiebra   (celdas 81-108)
```

### Flujo de datos entre secciones

```
datos_empresa.csv
       │
       ▼
  [S1 Ratios] ──────────────────► df_ratios.csv
                                        │
                    ┌───────────────────┤
                    │                   │
                    ▼                   ▼
            [S2 Forecast]        [S3 Anomalias]
                    │                   │
                    ▼                   ▼
            df_forecast.csv    df_anomalias.csv
                                        │
                                        ▼
                                 [S4 Clustering]
                                        │
                                        ▼
                                 df_clusters.csv
                                        │
                                        ▼
                                  [S5 Scoring]
                                        │
                                        ▼
                               df_scoring_final.csv
```

---

## Formato del CSV de entrada

```
fecha;206_aplicaciones_informaticas;210_terrenos_y_construcciones;...;calc_ebit;calc_bai
2024-01;13868,17;1150000,00;...;-67564,49;-39463,69
2024-02;...
```

| Parámetro | Valor |
|---|---|
| Separador | `;` (punto y coma) |
| Decimal | `,` (coma) |
| Encoding | `UTF-8` |
| Formato fecha | `AAAA-MM` |
| Nombre columnas | `[cuenta_pgc]_[descripcion_snake_case]` |
| Columnas `calc_*` | Generadas automáticamente — no incluir |
| Signos | Ingresos `+`, Gastos `-`, Resultados con su signo real |

El repositorio incluye `datos_empresa_ejemplo.csv` con **16 meses de datos sintéticos** coherentes contablemente para probar el notebook sin datos reales.

---

## Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/tuusuario/financial-analytics-ml.git
cd financial-analytics-ml

# 2. Crear entorno virtual
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Abrir Jupyter
jupyter notebook Analisis_Financiero_MFA_1_2.ipynb
```

---

## Dependencias principales

| Librería | Versión mínima | Uso |
|---|---|---|
| `pandas` | 1.5 | Manipulación del dataframe principal |
| `numpy` | 1.23 | Operaciones numéricas |
| `matplotlib` / `seaborn` | 3.6 / 0.12 | Visualización |
| `scikit-learn` | 1.1 | Isolation Forest, KMeans, métricas |
| `prophet` | 1.1 | Forecasting con estacionalidad |
| `pmdarima` | 2.0 | Auto-ARIMA con selección de parámetros |
| `tensorflow` | 2.10 | Autoencoder para detección de anomalías |
| `xgboost` | 1.7 | Modelo de scoring de quiebras |
| `imbalanced-learn` | 0.10 | SMOTE para balanceo del dataset UCI |
| `umap-learn` | 0.5 | Reducción dimensional 2D |
| `cryptography` | 38 | Cifrado AES de datos sensibles |

---

## Uso

### Ejecución con datos reales
1. Coloca `datos_empresa.csv` en la misma carpeta que el notebook
2. Ejecuta las celdas en orden de arriba a abajo
3. Cada sección exporta un CSV que alimenta a la siguiente
4. La última celda genera el informe HTML completo sin código visible

### Probar con datos sintéticos
```bash
cp datos_empresa_ejemplo.csv datos_empresa.csv
jupyter notebook Analisis_Financiero_MFA_1_2.ipynb
```

### Anonimizar datos para presentación
```python
# En la sección de anonimización del notebook
MODO     = 'anonimizar'
PASSWORD = 'tu_contrasena_secreta'   # no compartir
```
Genera `datos_anonimizados.csv` (compartible) y `clave_privada.enc` (privado).

---

## Sección 1 — Ratios PGC

Calcula **27 ratios financieros** agrupados en 5 categorías:

| Categoría | Ratios | Referencia |
|---|---|---|
| **Liquidez** | General, Inmediata, Acid Test, Fondo de Maniobra | Liquidez general > 1.5 holgado |
| **Endeudamiento** | Total, Autonomía, Apalancamiento, DFN, DFN/PN | Endeudamiento < 0.65 normal |
| **Rentabilidad** | ROA, ROE, Margen Bruto, EBIT, Neto | EBIT > 0% break-even |
| **Gestión** | PMC, PMP, PMA, Ciclo Maduración, Rotaciones | PMC < 60 días bien |
| **Cobertura** | EBITDA, Cobertura Intereses, DFN/EBITDA | Cobertura > 2.0x holgado |

Valida el cuadre del balance para cada mes con tolerancia de 1€.

---

## Sección 2 — Forecasting

Predice **6 meses hacia adelante** para 6 variables clave con selección automática de modelo por variable:

- **Prophet**: estacionalidad mensual Fourier, intervalos confianza 80%
- **ARIMA**: selección automática de parámetros p,d,q
- **Control de calidad**: series que cruzan el cero o forecast plano → Prophet forzado

---

## Sección 3 — Detección de anomalías

- **Isolation Forest**: 200 árboles, `contamination=0.10`
- **Autoencoder**: `Input(20)→16→8→[4]→8→16→Output(20)`, umbral `media+1.5σ`
- Alerta solo cuando **ambos modelos coinciden** (consenso)
- Heatmap de contribución por feature para identificar la causa contable

---

## Sección 4 — Clustering K-Means + UMAP

- Selección automática de k por índice de silueta (k=2..8)
- Perfil ejecutivo de cada cluster con Z-score vs media global
- Visualización 2D con UMAP (`n_neighbors=5`, `min_dist=0.2`)

---

## Sección 5 — Scoring de salud financiera

### Dataset de referencia
> Zieba, M., Tomczak, S.K., Tomczak, J.M. (2016). *Ensemble Boosted Trees with Synthetic Features Generation in Application to Bankruptcy Prediction*. Expert Systems with Applications.
> https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data

### Fórmula del score final
```
score_final = clip(
    score_modelo    * 0.80   ← (1 - P_quiebra) * 100
    - penal_anomalia * 0.15  ← score_combinado * 10
    - penal_cluster  * 0.05, ← -5 pts si cluster de mayor riesgo
    0, 100
)
```

### Niveles de salud

| Nivel | Score | Interpretación |
|---|---|---|
| 🟢 **EXCELENTE** | 80 - 100 | Posición muy sólida. Seguimiento rutinario. |
| 🟡 **BUENO** | 65 - 80 | Situación sana con algún ratio mejorable. |
| 🟠 **MODERADO** | 50 - 65 | Vulnerabilidades. Vigilancia recomendada. |
| 🔴 **ALERTA** | 35 - 50 | Deterioro financiero. Acción correctiva. |
| ⛔ **CRÍTICO** | 0 - 35 | Riesgo elevado. Intervención urgente. |

---

## Limitaciones

- Mínimo recomendado: **12 meses**. Óptimo: 36+.
- Scoring calibrado sobre empresas polacas cotizadas — indicador relativo, no probabilidad absoluta.
- Se mapean **54 de 64 ratios UCI** (los 10 restantes requieren cotización bursátil).

---

## Extensiones futuras

- Datos macroeconómicos como regresores (Euribor, IPC, PMI)
- Dashboard interactivo con Streamlit
- LSTM para series largas (>36 meses)
- Integración con ERP vía API

---

## Referencias

- Altman, E.I. (1968). *Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy*. Journal of Finance.
- Zieba, M. et al. (2016). *Ensemble Boosted Trees...* Expert Systems with Applications.
- Taylor & Letham (2018). *Forecasting at Scale*. The American Statistician.
- Liu et al. (2008). *Isolation Forest*. ICDM.
- McInnes et al. (2018). *UMAP*. arXiv.
- Chen & Guestrin (2016). *XGBoost*. KDD.
- Chawla et al. (2002). *SMOTE*. JAIR.

---

**Manuel Fernández Alonso** · manuelfernandezalonso@gmail.com  
*Desarrollado con asistencia de Claude (Anthropic) · Junio 2026*
