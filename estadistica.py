"""
Proyecto Final - Estadística Descriptiva
Problema: ¿Qué factores se relacionan con la calificación de un estudiante?
=======================================================================
Cada concepto se programa "a mano" (solo con operaciones básicas) y luego
se PRUEBA contra la función equivalente de NumPy / SciPy / scikit-learn.

Ejecutar:   python generar_datos.py   (solo si no tienes datos reales)
            python estadistica.py
Genera:     figuras/*.png  y  resultados.tex (tablas que usa el reporte)
"""

import csv
import math
import os
import sys
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans

# Trabajar siempre en la carpeta de este archivo (para que funcione
# con el botón de "play" de VS Code y desde la terminal)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Mostrar bien los acentos en la salida (consola de Windows / botón de play)
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------
# 0. Lectura de datos
# ---------------------------------------------------------------------
COLUMNAS = ["estudio", "sueno", "redes", "asistencia", "calificacion"]
NOMBRES = ["Estudio (h/sem)", "Sueño (h/noche)", "Redes (h/día)",
           "Asistencia (%)", "Calificación"]
CORTOS = ["Estudio", "Sueño", "Redes", "Asistencia", "Calificación"]

with open("datos_estudiantes.csv", encoding="utf-8") as fh:
    filas = list(csv.DictReader(fh))
X = np.array([[float(f[c]) for c in COLUMNAS] for f in filas])
n, p = X.shape
CAL = 4                       # índice de la columna calificación

os.makedirs("figuras", exist_ok=True)
AZUL, NARANJA, VERDE, ROJO = "#1b6ca8", "#e07b39", "#3a9d5d", "#c0392b"
COLORES = [VERDE, AZUL, NARANJA]
plt.rcParams.update({"figure.dpi": 150, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------------
# 1. Medidas de tendencia central
# ---------------------------------------------------------------------
def media(x):
    """Suma de los datos entre la cantidad de datos."""
    return sum(x) / len(x)


def mediana(x):
    """Valor que queda a la mitad cuando los datos se ordenan."""
    s = sorted(x)
    m = len(s) // 2
    return s[m] if len(s) % 2 == 1 else (s[m - 1] + s[m]) / 2


def moda(x):
    """Valor(es) que más se repiten y cuántas veces aparecen."""
    conteo = Counter(round(v, 6) for v in x)
    maximo = max(conteo.values())
    return sorted(v for v, f in conteo.items() if f == maximo), maximo


# ---------------------------------------------------------------------
# 2. Medidas de dispersión
# ---------------------------------------------------------------------
def varianza(x):
    """Varianza muestral: promedio de las distancias al cuadrado (entre n-1)."""
    m = media(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - 1)


def desviacion_estandar(x):
    return math.sqrt(varianza(x))


def covarianza(x, z):
    mx, mz = media(x), media(z)
    return sum((a - mx) * (b - mz) for a, b in zip(x, z)) / (len(x) - 1)


def matriz_covarianza(M):
    return np.array([[covarianza(M[:, i], M[:, j]) for j in range(M.shape[1])]
                     for i in range(M.shape[1])])


def correlacion(x, z):
    """Coeficiente de correlación de Pearson (entre -1 y 1)."""
    return covarianza(x, z) / (desviacion_estandar(x) * desviacion_estandar(z))


def matriz_correlacion(M):
    return np.array([[correlacion(M[:, i], M[:, j]) for j in range(M.shape[1])]
                     for i in range(M.shape[1])])


# ---------------------------------------------------------------------
# 3. Percentiles, cuartiles y deciles
# ---------------------------------------------------------------------
def percentil(x, q):
    """Percentil q (0-100) con interpolación lineal, posición h = (n-1)q/100."""
    s = sorted(x)
    h = (len(s) - 1) * q / 100
    abajo = math.floor(h)
    arriba = min(abajo + 1, len(s) - 1)
    return s[abajo] + (h - abajo) * (s[arriba] - s[abajo])


def cuartiles(x):
    return [percentil(x, q) for q in (25, 50, 75)]


def deciles(x):
    return [percentil(x, d) for d in range(10, 100, 10)]


# ---------------------------------------------------------------------
# 4. Tabla de frecuencias / histograma (regla de Sturges)
# ---------------------------------------------------------------------
def tabla_frecuencias(x):
    k = math.ceil(1 + math.log2(len(x)))
    lo, hi = min(x), max(x)
    ancho = (hi - lo) / k
    bordes = [lo + i * ancho for i in range(k + 1)]
    frec = [0] * k
    for v in x:
        i = 0                                   # clases [a, b); la última [a, b]
        while i < k - 1 and v >= bordes[i + 1]:
            i += 1
        frec[i] += 1
    return bordes, frec


# ---------------------------------------------------------------------
# 5. Ajuste de curvas por mínimos cuadrados
# ---------------------------------------------------------------------
def minimos_cuadrados(columnas, z):
    """Resuelve las ecuaciones normales (A^T A) b = A^T z."""
    A = np.column_stack(columnas)
    return np.linalg.solve(A.T @ A, A.T @ np.asarray(z))


def ajuste_polinomial(x, z, grado):
    x = np.asarray(x, float)
    return minimos_cuadrados([x ** g for g in range(grado + 1)], z)


def ajuste_logaritmico(x, z):
    """Modelo  y = a + b ln(x + 1)."""
    x = np.asarray(x, float)
    return minimos_cuadrados([np.ones_like(x), np.log(x + 1)], z)


def evaluar_poli(b, x):
    return sum(c * np.asarray(x, float) ** g for g, c in enumerate(b))


def evaluar_log(b, x):
    return b[0] + b[1] * np.log(np.asarray(x, float) + 1)


def r_cuadrada(z, z_pred):
    z = np.asarray(z)
    return 1 - np.sum((z - z_pred) ** 2) / np.sum((z - z.mean()) ** 2)


# ---------------------------------------------------------------------
# 6. Análisis de clusters: k-medias
# ---------------------------------------------------------------------
def estandarizar(M):
    """Convierte cada columna a puntaje z = (x - media) / desviación.
    Así ninguna variable pesa más sólo por estar en unidades más grandes."""
    medias = np.array([media(M[:, j]) for j in range(M.shape[1])])
    desv = np.array([desviacion_estandar(M[:, j]) for j in range(M.shape[1])])
    return (M - medias) / desv


def k_medias(M, k, iteraciones=300, semilla=0, reinicios=10):
    """Algoritmo de Lloyd con varios inicios; se queda con el de menor inercia."""
    rng = np.random.default_rng(semilla)
    mejor = None
    for _ in range(reinicios):
        centros = M[rng.choice(len(M), k, replace=False)]
        for _ in range(iteraciones):
            dist = ((M[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2)
            etq = dist.argmin(axis=1)
            nuevos = np.array([M[etq == j].mean(axis=0) if np.any(etq == j)
                               else centros[j] for j in range(k)])
            if np.allclose(nuevos, centros):
                break
            centros = nuevos
        inercia = ((M - centros[etq]) ** 2).sum()
        if mejor is None or inercia < mejor[2]:
            mejor = (etq, centros, inercia)
    return mejor


# =====================================================================
# PRUEBAS
# =====================================================================
def pruebas():
    res = {}

    def check(nombre, propio, libreria):
        ok = bool(np.allclose(propio, libreria, atol=1e-9))
        a, t = res.get(nombre, (0, 0))
        res[nombre] = (a + ok, t + 1)
        assert ok, f"Falla en {nombre}: {propio} vs {libreria}"

    for j in range(p):
        x = list(X[:, j])
        check("Media", media(x), np.mean(x))
        check("Mediana", mediana(x), np.median(x))
        check("Moda", moda(x)[0][0], stats.mode(X[:, j], keepdims=False).mode)
        check("Varianza", varianza(x), np.var(x, ddof=1))
        check("Desviación estándar", desviacion_estandar(x), np.std(x, ddof=1))
        check("Cuartiles", cuartiles(x), np.percentile(x, [25, 50, 75]))
        check("Deciles", deciles(x), np.percentile(x, range(10, 100, 10)))
        bordes, frec = tabla_frecuencias(x)
        check("Histograma", frec, np.histogram(x, bins=bordes)[0])
        check("Correlación con calificación", correlacion(X[:, j], X[:, CAL]),
              stats.pearsonr(X[:, j], X[:, CAL])[0] if j != CAL else 1.0)

    check("Matriz de covarianza", matriz_covarianza(X), np.cov(X, rowvar=False))
    check("Matriz de correlación", matriz_correlacion(X), np.corrcoef(X, rowvar=False))
    x, z = X[:, 0], X[:, CAL]
    for g in (1, 2):
        check("Ajuste polinomial", ajuste_polinomial(x, z, g), np.polyfit(x, z, g)[::-1])
    check("Ajuste logarítmico", ajuste_logaritmico(x, z),
          np.polyfit(np.log(x + 1), z, 1)[::-1])
    Z = estandarizar(X)
    check("Estandarización", Z, stats.zscore(X, ddof=1))
    ref = KMeans(3, n_init=10, random_state=0).fit(Z).inertia_
    check("k-medias (inercia)", k_medias(Z, 3)[2], ref)
    return res


# =====================================================================
# ANÁLISIS DE CLUSTERS (se usa en gráficas y tablas)
# =====================================================================
Z = estandarizar(X)
INERCIAS = [k_medias(Z, k)[2] for k in range(1, 9)]
_etq, _, INERCIA3 = k_medias(Z, 3)
# Ordenar los clusters de más a menos horas de estudio para nombrarlos
_prom = [X[_etq == c, 0].mean() for c in range(3)]
_orden = np.argsort(_prom)[::-1]
GRUPO = np.array([int(np.where(_orden == c)[0][0]) for c in _etq])
NOMBRES_GRUPO = ["Dedicados", "Regulares", "Distraídos"]


# =====================================================================
# GRÁFICAS
# =====================================================================
def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(f"figuras/{nombre}.png")
    plt.close(fig)


def graficas():
    # Histogramas
    fig, axs = plt.subplots(2, 3, figsize=(10, 6))
    for j, ax in enumerate(axs.flat[:p]):
        bordes, _ = tabla_frecuencias(list(X[:, j]))
        ax.hist(X[:, j], bins=bordes, color=AZUL, edgecolor="white")
        ax.axvline(media(X[:, j]), color=ROJO, lw=1.6, label="Media")
        ax.axvline(mediana(list(X[:, j])), color="#222", ls="--", lw=1.6, label="Mediana")
        ax.set_title(NOMBRES[j]); ax.set_ylabel("Estudiantes")
    axs.flat[0].legend(frameon=False, fontsize=8)
    axs.flat[-1].axis("off")
    guardar(fig, "histogramas")

    # Histograma de calificación con línea de aprobación
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bordes, _ = tabla_frecuencias(list(X[:, CAL]))
    ax.hist(X[:, CAL], bins=bordes, color=AZUL, edgecolor="white")
    ax.axvline(6, color=ROJO, lw=2, label="Mínimo aprobatorio (6)")
    ax.set_xlabel("Calificación"); ax.set_ylabel("Estudiantes")
    ax.set_title("Distribución de calificaciones"); ax.legend(frameon=False)
    guardar(fig, "hist_calificacion")

    # Caja y bigote de cada variable (escalas distintas -> un panel por variable)
    fig, axs = plt.subplots(1, p, figsize=(11, 3.6))
    for j, ax in enumerate(axs):
        ax.boxplot(X[:, j], widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="#cfe0ef"), medianprops=dict(color=ROJO))
        ax.set_title(CORTOS[j]); ax.set_xticks([])
    guardar(fig, "caja_variables")

    # Calificación por grupo (cluster)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bp = ax.boxplot([X[GRUPO == g, CAL] for g in range(3)], tick_labels=NOMBRES_GRUPO,
                    patch_artist=True, medianprops=dict(color="black"))
    for caja, c in zip(bp["boxes"], COLORES):
        caja.set_facecolor(c); caja.set_alpha(0.6)
    ax.axhline(6, color=ROJO, ls=":", lw=1.5)
    ax.set_ylabel("Calificación"); ax.set_title("Calificación por tipo de estudiante")
    guardar(fig, "caja_grupos")

    # Mapa de calor de correlación
    R = matriz_correlacion(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(p), CORTOS, rotation=30, ha="right"); ax.set_yticks(range(p), CORTOS)
    for i in range(p):
        for j in range(p):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(R[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Matriz de correlación")
    guardar(fig, "correlacion")

    # 4 gráficos XY: cada factor contra la calificación
    fig, axs = plt.subplots(2, 2, figsize=(9, 7))
    for j, ax in enumerate(axs.flat):
        x, z = X[:, j], X[:, CAL]
        ax.scatter(x, z, s=14, color=AZUL, alpha=0.7)
        b = ajuste_polinomial(x, z, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, evaluar_poli(b, xs), color=ROJO, lw=1.8)
        ax.set_xlabel(NOMBRES[j]); ax.set_ylabel("Calificación")
        ax.set_title(f"r = {correlacion(x, z):.3f}")
    guardar(fig, "xy")

    # Ajuste de curvas: calificación vs horas de estudio
    x, z = X[:, 0], X[:, CAL]
    xs = np.linspace(0, x.max(), 200)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(x, z, s=14, color="#888", label="Estudiantes")
    b1, b2, bl = ajuste_polinomial(x, z, 1), ajuste_polinomial(x, z, 2), ajuste_logaritmico(x, z)
    ax.plot(xs, evaluar_poli(b1, xs), color=AZUL, lw=2,
            label=f"Lineal ($R^2$={r_cuadrada(z, evaluar_poli(b1, x)):.3f})")
    ax.plot(xs, evaluar_poli(b2, xs), color=NARANJA, lw=2, ls="--",
            label=f"Cuadrático ($R^2$={r_cuadrada(z, evaluar_poli(b2, x)):.3f})")
    ax.plot(xs, evaluar_log(bl, xs), color=VERDE, lw=2.4, ls="-.",
            label=f"Logarítmico ($R^2$={r_cuadrada(z, evaluar_log(bl, x)):.3f})")
    ax.set_xlabel("Horas de estudio a la semana"); ax.set_ylabel("Calificación")
    ax.set_title("Ajuste de curvas"); ax.legend(frameon=False)
    guardar(fig, "ajuste")

    # Residuos de lineal vs logarítmico
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, pred, tit, c in [(axs[0], evaluar_poli(b1, x), "Lineal", AZUL),
                             (axs[1], evaluar_log(bl, x), "Logarítmico", VERDE)]:
        ax.scatter(x, z - pred, s=12, color=c); ax.axhline(0, color="black", lw=1)
        ax.set_title(f"Residuos modelo {tit.lower()}"); ax.set_xlabel("Horas de estudio")
    axs[0].set_ylabel("Real − predicho")
    guardar(fig, "residuos")

    # Método del codo
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(range(1, 9), INERCIAS, "o-", color=AZUL)
    ax.plot(3, INERCIAS[2], "o", ms=12, mfc="none", mec=ROJO, mew=2)
    ax.set_xlabel("Número de grupos k"); ax.set_ylabel("Inercia")
    ax.set_title("Método del codo")
    guardar(fig, "codo")

    # Clusters
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for g in range(3):
        m = GRUPO == g
        axs[0].scatter(X[m, 0], X[m, 2], s=16, color=COLORES[g], label=NOMBRES_GRUPO[g])
        axs[1].scatter(X[m, 0], X[m, CAL], s=16, color=COLORES[g], label=NOMBRES_GRUPO[g])
    axs[0].set_xlabel("Horas de estudio (sem)"); axs[0].set_ylabel("Horas en redes (día)")
    axs[1].set_xlabel("Horas de estudio (sem)"); axs[1].set_ylabel("Calificación")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Grupos encontrados por k-medias (k = 3)")
    guardar(fig, "clusters")


# =====================================================================
# TABLAS Y NÚMEROS PARA LATEX
# =====================================================================
def f(v, d=2):
    return f"{v:.{d}f}"


def tablas_latex(res):
    L = []
    cab = " & ".join(CORTOS)
    tab = "l" + "r" * p

    def macro(nombre, valor):
        L.append(r"\newcommand{\%s}{%s}" % (nombre, valor))

    def tabla(nombre, encabezado, filas, cols=tab):
        L.append(r"\newcommand{\%s}{\begin{tabular}{%s}\toprule" % (nombre, cols))
        L.append(encabezado + r" \\ \midrule")
        for fl in filas:
            L.append(fl if fl.startswith("\\") else fl + r" \\")
        L.append(r"\bottomrule\end{tabular}}")

    col = lambda j: list(X[:, j])
    tabla("TablaDatos", "Estudiante & " + cab,
          [f"{i + 1} & " + " & ".join(f"{v:g}" for v in X[i]) for i in range(8)]
          + [r"$\vdots$ & " + " & ".join([r"$\vdots$"] * p)])

    fmt_moda = lambda j: ", ".join(f"{m:g}" for m in moda(col(j))[0]) + f" ({moda(col(j))[1]})"
    tabla("TablaResumen", "Medida & " + cab, [
        "Media & " + " & ".join(f(media(col(j))) for j in range(p)),
        "Mediana & " + " & ".join(f(mediana(col(j))) for j in range(p)),
        "Moda (frec.) & " + " & ".join(fmt_moda(j) for j in range(p)),
        "Varianza & " + " & ".join(f(varianza(col(j))) for j in range(p)),
        "Desv. estándar & " + " & ".join(f(desviacion_estandar(col(j))) for j in range(p)),
        "Mínimo & " + " & ".join(f"{X[:, j].min():g}" for j in range(p)),
        "Máximo & " + " & ".join(f"{X[:, j].max():g}" for j in range(p)),
        r"Coef. variación (\%) & " + " & ".join(
            f(100 * desviacion_estandar(col(j)) / media(col(j)), 1) for j in range(p)),
    ])

    filas = []
    for q in range(10, 100, 10):
        et = f"$D_{{{q // 10}}}$"
        if q == 50:
            et += r" $=Q_2$"
        filas.append(et + " & " + " & ".join(f(percentil(col(j), q)) for j in range(p)))
        if q in (20, 70):
            qq = 25 if q == 20 else 75
            filas.append(f"$Q_{{{1 if qq == 25 else 3}}}$ & " +
                         " & ".join(f(percentil(col(j), qq)) for j in range(p)))
    filas.append(r"\midrule")
    filas.append("RIC & " + " & ".join(
        f(percentil(col(j), 75) - percentil(col(j), 25)) for j in range(p)))
    tabla("TablaPercentiles", "Percentil & " + cab, filas)

    for nombre, M, d in [("TablaCovarianza", matriz_covarianza(X), 2),
                         ("TablaCorrelacion", matriz_correlacion(X), 3)]:
        tabla(nombre, " & " + cab,
              [CORTOS[i] + " & " + " & ".join(f(M[i, j], d) for j in range(p)) for i in range(p)])

    bordes, frec = tabla_frecuencias(col(CAL))
    filas, acum = [], 0
    for i in range(len(frec)):
        acum += frec[i]
        cierre = "]" if i == len(frec) - 1 else ")"
        filas.append(f"{{}}[{f(bordes[i])}, {f(bordes[i + 1])}{cierre} & "
                     f"{f((bordes[i] + bordes[i + 1]) / 2)} & {frec[i]} & "
                     f"{f(100 * frec[i] / n, 1)} & {acum}")
    tabla("TablaFrecuencias", r"Clase & Marca & $f_i$ & \% & $F_i$", filas, "crrrr")

    # Ajustes
    x, z = X[:, 0], X[:, CAL]
    b1, b2, bl = ajuste_polinomial(x, z, 1), ajuste_polinomial(x, z, 2), ajuste_logaritmico(x, z)
    sg = lambda v: f"+ {abs(v):.4f}" if v >= 0 else f"- {abs(v):.4f}"
    r2 = lambda pr: f(r_cuadrada(z, pr), 4)
    tabla("TablaAjuste", r"Modelo & Ecuación & $R^2$", [
        f"Lineal & $\\hat y = {b1[0]:.4f} {sg(b1[1])}\\,x$ & {r2(evaluar_poli(b1, x))}",
        f"Cuadrático & $\\hat y = {b2[0]:.4f} {sg(b2[1])}\\,x {sg(b2[2])}\\,x^2$ & {r2(evaluar_poli(b2, x))}",
        f"Logarítmico & $\\hat y = {bl[0]:.4f} {sg(bl[1])}\\,\\ln(x+1)$ & {r2(evaluar_log(bl, x))}",
    ], "llr")
    macro("LinA", f(b1[0], 3)); macro("LinB", f(b1[1], 3))
    macro("LogA", f(bl[0], 3)); macro("LogB", f(bl[1], 3))
    macro("RdosLin", f(r_cuadrada(z, evaluar_poli(b1, x)), 3))
    macro("RdosCuad", f(r_cuadrada(z, evaluar_poli(b2, x)), 3))
    vertice = -b2[1] / (2 * b2[2])                  # máximo de la parábola
    macro("Vertice", f(vertice, 1))
    macro("NArribaVertice", int((x > vertice).sum()))
    macro("RdosLog", f(r_cuadrada(z, evaluar_log(bl, x)), 3))
    macro("RdosLogPct", f(100 * r_cuadrada(z, evaluar_log(bl, x)), 1))
    # Predicciones del modelo logarítmico
    for h, nom in [(2, "Dos"), (5, "Cinco"), (10, "Diez"), (15, "Quince"), (20, "Veinte")]:
        macro("Pred" + nom, f(evaluar_log(bl, h), 1))
    macro("GananciaCincoDiez", f(evaluar_log(bl, 10) - evaluar_log(bl, 5), 1))
    macro("MaxEstudio", f"{x.max():g}")
    macro("GananciaQuinceVeinte", f(evaluar_log(bl, 20) - evaluar_log(bl, 15), 1))
    # Horas para aprobar con 6 según el modelo log: a + b ln(x+1) = 6
    macro("HorasAprobar", f(math.exp((6 - bl[0]) / bl[1]) - 1, 1))

    # Correlaciones con calificación
    for j, nom in enumerate(["Estudio", "Sueno", "Redes", "Asistencia"]):
        r = correlacion(X[:, j], X[:, CAL])
        macro("R" + nom, f(r, 3))
        macro("RR" + nom, f(100 * r ** 2, 1))
    macro("REstudioRedes", f(correlacion(X[:, 0], X[:, 2]), 3))

    # Datos generales
    macro("N", n)
    reprob = int((X[:, CAL] < 6).sum())
    macro("Reprobados", reprob); macro("PctReprobados", f(100 * reprob / n, 1))
    macro("MediaCal", f(media(col(CAL)))); macro("MedianaCal", f(mediana(col(CAL))))
    macro("DesvCal", f(desviacion_estandar(col(CAL))))
    macro("QunoCal", f(percentil(col(CAL), 25))); macro("QtresCal", f(percentil(col(CAL), 75)))
    macro("DnueveCal", f(percentil(col(CAL), 90))); macro("DunoCal", f(percentil(col(CAL), 10)))
    macro("MediaEstudio", f(media(col(0)), 1)); macro("MedianaEstudio", f(mediana(col(0)), 1))
    macro("MediaRedes", f(media(col(2)), 1)); macro("MediaSueno", f(media(col(1)), 1))
    macro("DnueveEstudio", f(percentil(col(0), 90), 0))

    # Clusters
    macro("Inercia", f(INERCIA3))
    tabla("TablaCodo", "$k$ & " + " & ".join(str(k) for k in range(1, 9)),
          ["Inercia & " + " & ".join(f(v, 1) for v in INERCIAS)], "l" + "c" * 8)
    filas = []
    for g in range(3):
        m = GRUPO == g
        filas.append(f"{NOMBRES_GRUPO[g]} & {m.sum()} & " + " & ".join(
            f(X[m, j].mean(), 1) for j in range(p)) +
            f" & {f(100 * (X[m, CAL] < 6).mean(), 0)}\\%")
    tabla("TablaClusters", "Grupo & $n$ & " + cab + r" & Reprob.", filas, "lr" + "r" * p + "r")
    for g, nom in enumerate(["Ded", "Reg", "Dis"]):
        m = GRUPO == g
        macro("Cal" + nom, f(X[m, CAL].mean(), 1))
        macro("N" + nom, int(m.sum()))
        macro("Est" + nom, f(X[m, 0].mean(), 1))
        macro("Red" + nom, f(X[m, 2].mean(), 1))
        macro("Sue" + nom, f(X[m, 1].mean(), 1))
        macro("Rep" + nom, f(100 * (X[m, CAL] < 6).mean(), 0))

    # Pruebas
    tabla("TablaPruebas", r"Función propia & Casos & Resultado",
          [f"{k} & {a}/{t} & {'Aprobada' if a == t else 'Falló'}" for k, (a, t) in res.items()],
          "lcc")
    macro("TotalPruebas", sum(t for _, t in res.values()))

    with open("resultados.tex", "w", encoding="utf-8") as fh:
        fh.write("% Generado automáticamente por estadistica.py -- no editar a mano\n")
        fh.write("\n".join(str(l) for l in L) + "\n")


def escribir_apendice():
    """Parte este mismo archivo en bloques (uno por función) y pone una
    etiqueta en cada uno, para que el reporte tenga links directos al código."""
    with open(__file__, encoding="utf-8") as fh:
        lineas = fh.read().split("\n")
    if lineas and lineas[-1] == "":
        lineas.pop()
    cortes = [(1, "inicio")]
    for i, linea in enumerate(lineas, start=1):
        if linea.startswith("def "):
            cortes.append((i, linea[4:linea.index("(")]))
        elif linea.startswith("if __name__"):
            cortes.append((i, "principal"))
    with open("codigo_apendice.tex", "w", encoding="utf-8") as fh:
        for k, (ini, nombre) in enumerate(cortes):
            fin = cortes[k + 1][0] - 1 if k + 1 < len(cortes) else len(lineas)
            fh.write("\\phantomsection\\label{cod:%s}\n" % nombre)
            fh.write("\\lstinputlisting[firstline=%d,lastline=%d,firstnumber=%d]"
                     "{estadistica.py}\n" % (ini, fin, ini))


if __name__ == "__main__":
    res = pruebas()
    print("PRUEBAS (función propia vs librería):")
    for k, (a, t) in res.items():
        print(f"  {k:<30} {a}/{t}")
    print(f"\nEstudiantes: {n}")
    for j in range(p):
        x = list(X[:, j])
        print(f"  {NOMBRES[j]:<17} media={media(x):6.2f}  mediana={mediana(x):6.2f}  "
              f"s={desviacion_estandar(x):5.2f}  r con calificación={correlacion(X[:, j], X[:, CAL]):6.3f}")
    graficas()
    tablas_latex(res)
    escribir_apendice()
    print("\nListo: se generaron figuras/, resultados.tex y codigo_apendice.tex")
