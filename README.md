# Proyecto Final de Estadística Descriptiva

**¿Qué hábitos se relacionan con la calificación de un estudiante?**

Probabilidad y Estadística · Carlos Sánchez Solórzano · Diciembre 2026

## De qué trata

Analicé a 120 estudiantes con 5 variables: horas de estudio, horas de sueño, horas en redes sociales, asistencia y calificación final.

Todas las herramientas de estadística descriptiva están programadas a mano en Python. Cada una se comprueba automáticamente contra las librerías NumPy, SciPy y scikit-learn.

> Los datos son **simulados** con `generar_datos.py`. Para usar datos reales basta con reemplazar `datos_estudiantes.csv` por otro con las mismas columnas.

## Resultados principales

- **Estudiar** es lo que más se relaciona con la calificación. Las **redes sociales** tienen una relación negativa.
- Cada hora extra de estudio ayuda, pero **cada vez menos** (rendimientos decrecientes).
- El análisis de clusters encontró **3 tipos de estudiante**: dedicados, regulares y distraídos.

![Correlación](figuras/correlacion.png)
![Ajuste de curvas](figuras/ajuste.png)
![Clusters](figuras/clusters.png)

## Contenido

| Archivo | Qué es |
|---|---|
| `generar_datos.py` | Genera los datos de 120 estudiantes (semilla fija, siempre salen iguales) |
| `datos_estudiantes.csv` | La tabla de datos |
| `estadistica.py` | Programa principal: cálculos, pruebas y gráficas |
| `reporte.tex` / `reporte.pdf` | Reporte en LaTeX y su PDF |
| `resultados.tex`, `codigo_apendice.tex` | Archivos que genera el programa para el reporte |
| `figuras/` | Todas las gráficas |

## Conceptos incluidos

Media · Mediana · Moda · Varianza · Desviación estándar · Covarianza · Matriz de covarianza · Correlación · Matriz de correlación · Percentiles (cuartiles y deciles) · Histograma · Diagrama de caja y bigote · Gráficos XY · Ajuste de curvas · Análisis de clusters (k-medias)

## Cómo ejecutarlo

```bash
pip install numpy scipy matplotlib scikit-learn
python generar_datos.py
python estadistica.py
```

Para generar el PDF, compila `reporte.tex` con pdflatex (dos veces) o súbelo a [Overleaf](https://www.overleaf.com).
