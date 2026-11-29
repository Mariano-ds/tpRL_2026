# Reproducibilidad — TP Decision Transformer e IQL

Complemento de `reporte.md`: cómo se ejecutaron los experimentos, con qué código, semillas y versiones, y cuánto tardó cada etapa.

**Qué se entrega.**

| Entregable | Contenido |
|---|---|
| Notebook ejecutada | todas las celdas con su salida: preparación, configuración, barridos, corridas finales, tablas y gráficos |
| `modelos.zip` | todo el código propio (ver abajo). Es el mismo archivo con el que se generaron los resultados |
| `reporte.md` | el reporte: problema, protocolo, decisiones, interpretación de la evidencia, comparación DT/IQL, conclusiones y límites |
| `resultados.md` | tablas de resultados, observaciones de cada tabla y curvas |
| ZIP con `figuras/` | la carpeta `figuras/` con las 7 imágenes que muestra `resultados.md`: curvas del DT y de IQL y gráficos de return conditioning |
| `exploracion.md` | exploración de los datos |
| `metricas.md` | explicación de las métricas de evaluación |
| `reproducibilidad.md` | este documento |

El ZIP de las figuras tiene que descomprimirse en la misma carpeta que los archivos Markdown, de modo que quede `figuras/` junto a `resultados.md`. Así funcionan las rutas de las imágenes (`figuras/<nombre>.png`); si no, las figuras de `resultados.md` no se ven. Este ZIP no hace falta para reproducir los experimentos: la notebook vuelve a generar las imágenes en Drive, en la celda 7.

No se entregan los datos ni el código del protocolo, que vienen del repositorio del TP, ni los checkpoints, que quedan en Google Drive.

**Código.**
- **Repositorio del TP** (lo clona la notebook): datos, protocolo común (`protocolo/`, usado sin modificar) y `requirements.txt`.
- **`modelos.zip`** (código propio, se sube a la notebook). Su raíz es `modelos/`, así que se descomprime directamente en `2026/tp`, junto a `protocolo/`. No incluye datos, resultados ni checkpoints. Contiene:
  - `comun.py`, `dt.py`, `iql.py`, `entrenar.py`, `evaluar_lotes.py`, `evaluar_modelo.py`, `experimentos.py` y `reporte.py`;
  - `empaquetar.py`, que genera el propio ZIP (`python -m modelos.empaquetar`);
  - `README.md`, con los comandos para ejecutar todo sin la notebook;
  - `tests/`: no fuga del DT, alineación entre política y entrenamiento, expectil, gradientes separados, paso terminal y equivalencia del evaluador por lotes. Junto con `protocolo/tests` suman 53 tests, todos aprobados en Colab.

**Cómo reproducir.**
1. Abrir la notebook en Google Colab con un entorno de ejecución con GPU.
2. Subir `modelos.zip` a los archivos de la notebook (`/content`). Si no está, la celda que lo descomprime abre un selector para subirlo.
3. Ejecutar las celdas en orden. La carpeta de Google Drive para los resultados se define en la celda 1.

Las celdas de preparación, sin numerar y antes de la celda 1:
- clonan el repositorio del TP desde GitHub e instalan sus dependencias;
- descomprimen `modelos.zip` en `2026/tp`, junto a `protocolo/`;
- verifican el entorno (GPU y versiones de numpy y pandas);
- corren los tests.

Al reiniciar el entorno de Colab, `/content` se borra: hay que volver a ejecutar las celdas de preparación y la celda 1, y volver a subir el ZIP.

Los resultados se escriben en Drive (variable `TP_OUTPUTS`). Si la sesión se corta, volver a ejecutar la misma celda retoma desde los checkpoints y evaluaciones ya guardados. Por eso, si se cambia el ZIP después de las corridas, los resultados de Drive no se recalculan solos; cualquier cambio de código posterior a una corrida se registra en la bitácora.

Las corridas del 24/11/2026 tomaron el ZIP de un repositorio del grupo; después la notebook pasó a usar el ZIP subido a sus propios archivos. El `modelos.zip` que se entrega tiene que ser el mismo archivo que se usó en esas corridas. [VERIFICAR antes de entregar que el ZIP entregado coincide con el usado en las corridas.]

**Celdas y etapas.**

| Celda | Título en la notebook | Qué hace | Partición | Dónde se usa |
|---|---|---|---|---|
| — | (preparación) | repositorio del TP, `modelos.zip`, verificación del entorno, tests | — | este documento |
| 1 | Configuración: Drive, GPU y función de ejecución | monta Drive, define `TP_OUTPUTS`, exige GPU y define `correr` | — | este documento |
| 2 | Entrenamiento y validación con logs random | barridos del DT (retorno pedido) y de IQL (γ, τ, β) | val | reporte §4.2 y §6; resultados, Tabla 4 |
| 3 | Barrido del DT con logs mixto | genera los logs `mixto` y elige el retorno pedido al DT | val | reporte §7; resultados, sección 4 |
| 4 | Hiperparámetros elegidos en validación | muestra `puntajes.csv` y `elegido.json` de cada barrido | val | resultados, sección 4 |
| 5 | Corridas finales con logs random (3 semillas, test) | entrena las semillas 1 y 2 y evalúa en test, incluido el barrido de retornos del DT | test | reporte §5 y §6; resultados, Tablas 1, 1b, 1c, 2 y 2b |
| 6 | Corridas finales con logs mixto (calidad de los logs) | entrena con logs `mixto` y evalúa en test | test | reporte §7; resultados, Tabla 3 |
| 7 | Reportes y gráficos | genera tablas, gráficos de return conditioning, comparación de logs y curvas | — | resultados, Tablas 1–3 y Figuras 1–3 |

Las celdas 2, 3, 5, 6 y 7 ejecutan los módulos de `modelos/` por línea de comandos, con la función `correr` de la celda 1 (`python -m modelos.experimentos …`, `python -m modelos.reporte …`). Su salida queda en la notebook y en `ejecucion.log`, en Drive. Para reproducir sin Colab, los mismos comandos se ejecutan en el mismo orden desde una terminal en `2026/tp`, como se indica en `modelos/README.md`, incluido en el ZIP.

**Evaluación por lotes.** DT e IQL se evalúan con un evaluador por lotes (`evaluar_lotes.py`) que reproduce `protocolo.evaluar.evaluate`. Usa las mismas sesiones, los mismos generadores aleatorios por sesión y las mismas funciones de métricas, pero calcula los puntajes de todas las sesiones en una sola llamada al modelo por paso. Los tests verifican la equivalencia:
- con las líneas base, el resultado es exacto;
- con DT e IQL coinciden las recomendaciones y los retornos, y el NDCG es igual salvo redondeo de float32.

**Semillas.**

| Uso | Semilla |
|---|---|
| Partición train/val (`split_by_user`) | 0 |
| Generación de logs `mixto`: train / val | 0 / 1 |
| Entrenamiento (finales) | 0, 1, 2 (la 0 se reutiliza del barrido) |
| Sesiones de evaluación en test | 0, 1, 2 |
| Sesiones de evaluación en val (selección) | 0 |

**Artefactos** (en `TP_OUTPUTS/netflix_<logs>/`):
- por corrida, `config.json` (argumentos, versiones, soporte de retornos de train), `curvas.csv`, `curvas_pasos.csv`, `checkpoint.pt` y `ultimo.pt`;
- `barridos/` con la selección en val;
- `final/` con las evaluaciones en test y las tablas.

**Versiones** (registradas en el `config.json` de cada corrida): Python 3.13.16, torch 2.14.1+cu130 (CUDA 13.0), numpy 2.4.6 y pandas 2.2.3, en Google Colab con GPU NVIDIA Tesla T4 (15 GB, driver 580.82.07).

**Tiempos** (de `ejecucion.log` y las marcas de tiempo de los archivos; corrida del 24/11/2026):

| Etapa | Duración aprox. |
|---|---:|
| Barrido del DT, logs `random` (1 entrenamiento + 36 evaluaciones en val) | 3 min |
| Barrido de IQL, logs `random` (8 entrenamientos + 64 evaluaciones en val) | 10 min |
| Barrido del DT, logs `mixto` (incluye generar los logs `mixto`) | 6 min |
| Tests | 0,5 min |
| Final `random` (6 entrenamientos nuevos, líneas base y 3 × 52 evaluaciones en test: 13 políticas × 4 condiciones) | 29 min |
| Final `mixto` (8 entrenamientos nuevos, líneas base y 3 × 20 evaluaciones en test) | 20 min |
| **Total** | **≈ 70 min** |

Cada entrenamiento tarda ≈ 2 min (DT) o ≈ 1 min (IQL). Cada evaluación de un modelo en una condición tarda ≈ 2–3 s con el evaluador por lotes.

**Uso de test.** Test se evaluó una sola vez por política, en las corridas `final`, sin `--force-eval`. La corrida `final` con logs `mixto` se lanzó dos veces; la segunda encontró las evaluaciones ya hechas ("Ya evaluado") y solo regeneró la tabla.
