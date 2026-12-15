"""
Genera datos SIMULADOS de 120 estudiantes y los guarda en datos_estudiantes.csv

Si haces una encuesta real (por ejemplo con Google Forms), no necesitas este
archivo: guarda tus respuestas en datos_estudiantes.csv con las mismas columnas
y corre directamente estadistica.py.

Columnas:
  estudio      horas de estudio a la semana
  sueno        horas de sueño por noche (promedio)
  redes        horas en redes sociales al día (promedio)
  asistencia   porcentaje de asistencia a clases
  calificacion calificación final (0 a 10)
"""
import csv
import os
import sys
import numpy as np

# Trabajar siempre en la carpeta de este archivo (para que funcione
# con el botón de "play" de VS Code y desde la terminal)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Mostrar bien los acentos en la salida (consola de Windows / botón de play)
sys.stdout.reconfigure(encoding="utf-8")

rng = np.random.default_rng(2026)   # semilla fija: siempre salen los mismos datos

# Tres perfiles "ocultos" de estudiantes (el análisis de clusters
# debería poder encontrarlos sin saber que existen)
perfiles = [
    # (cantidad, estudio, sueño, redes, asistencia)  -> (media, desviación)
    (40, (14, 3.0), (7.5, 0.7), (2.0, 0.8), (94, 4)),   # dedicados
    (45, (8, 2.5), (6.5, 0.8), (3.5, 1.0), (84, 6)),    # regulares
    (35, (3.5, 2.0), (5.5, 0.9), (6.0, 1.2), (70, 8)),  # distraídos
]

filas = []
for n, e, s, r, a in perfiles:
    estudio = np.clip(np.round(rng.normal(*e, n)), 0, 25)
    sueno = np.clip(np.round(rng.normal(*s, n) * 2) / 2, 4, 9.5)
    redes = np.clip(np.round(rng.normal(*r, n) * 2) / 2, 0.5, 10)
    asistencia = np.clip(np.round(rng.normal(*a, n)), 40, 100)
    # Modelo de la calificación: estudiar ayuda pero cada hora extra ayuda
    # un poco menos (logaritmo); dormir y asistir ayudan; las redes restan.
    calif = (2.6 + 2.2 * np.log(1 + estudio) + 0.35 * (sueno - 6.5)
             - 0.18 * redes + 0.03 * (asistencia - 80)
             + rng.normal(0, 0.6, n))
    calif = np.clip(np.round(calif, 1), 0, 10)
    filas += list(zip(estudio, sueno, redes, asistencia, calif))

orden = rng.permutation(len(filas))          # revolver a los estudiantes
with open("datos_estudiantes.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["estudio", "sueno", "redes", "asistencia", "calificacion"])
    for i in orden:
        e, s, r, a, c = filas[i]
        w.writerow([int(e), s, r, int(a), c])

print(f"Se generaron {len(filas)} estudiantes en datos_estudiantes.csv")
