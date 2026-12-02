# Bitácora de decisiones — TP Decision Transformer e IQL

Registro breve de las decisiones técnicas del trabajo, por qué se tomaron y cómo se verificaron. El detalle está en `reporte.md` (interpretación), `resultados.md` (cifras) y `reproducibilidad.md` (ejecución).

---

## 1. Cronología

| Fecha | Hito |
|---|---|
| — | Implementación de `modelos/` (DT, IQL, entrenamiento, evaluación, experimentos, reportes) y tests, sin modificar `protocolo/` |
| — | Pruebas locales en CPU; se agrega el evaluador por lotes y se pasa la ejecución a Google Colab con GPU |
| 24/11/2026 | Primera corrida completa en Colab (≈ 70 min): barridos en validación, corridas finales con logs `random` y `mixto`, tablas y gráficos |
| 01/12/2026 | Corrección del recorte de gradientes en IQL, test nuevo y corrida completa desde cero (≈ 75 min). Los resultados del reporte son de esta corrida |

---

## 2. Datos y formulación

| Decisión | Motivo | Verificación |
|---|---|---|
| Episodios de 20 pasos consecutivos (`make_episodes`), con R̂ calculado dentro del episodio | La escala del retorno de train (20–100) coincide con la de una sesión evaluada; DT e IQL usan los mismos episodios | Soporte de retornos de train registrado en `config.json` (26–97 con logs `random`) |
| Partición `split_by_user` 90/10, semilla 0; test se usa solo en las corridas finales | Separar selección de hiperparámetros y evaluación final, como pide la consigna | Validación con 1.600 usuarios; test evaluado una vez por política en cada corrida |
| Logs `mixto` con semilla 0 (train) y 1 (val); líneas base ajustadas con los mismos logs que los modelos | Comparar con las líneas base en igualdad de condiciones | Caché de logs en Drive; `popularity` e `item_mean` cambian como predice el protocolo |
| Recompensa = rating; el retorno evaluado es la suma sin descontar | Es la definición del protocolo; γ solo afecta el entrenamiento de IQL | — |

---

## 3. Decision Transformer

| Decisión | Motivo | Verificación |
|---|---|---|
| Tokens intercalados (R̂_t, s_t, a_t); s_t = grupo + rating del paso anterior; a_t se predice desde la salida de s_t; máscara causal 3T × 3T | Implementación clásica del DT; el estado mínimo evita duplicar el historial que ya está en los tokens a_<t | Test de no fuga: alterar a_t, R̂ y el estado de los pasos ≥ t no cambia las logits del paso t |
| Salida con pesos compartidos con los embeddings de ítems; ítems ya mostrados con logits −∞ | Menos parámetros; no recomendar repetidos | Test de alineación entre política y entrenamiento |
| *Group dropout* del 30 % (también en IQL) | Que un mismo modelo sirva con grupo visible y oculto | Evaluación en las cuatro condiciones |
| Dropout 0 | En CPU, cada capa de dropout costaba ≈ 0,1 s por lote, casi el triple del paso completo | `config.json` de las corridas en Colab |
| AdamW (lr 1e-3, weight decay 0,1), OneCycle, 10 épocas; checkpoint con menor cross-entropy de validación | Regularización sin dropout; evitar el sobreajuste que muestran las curvas desde la época 7 | Curvas del DT (`resultados.md`, Figura 2) |
| Retorno pedido elegido en validación entre p10, p25, p50, p75, p90, p99, máximo, máximo + 10 y máximo + 20 | Barrido de return conditioning dentro y fuera del soporte; criterio: normalizado promedio en las cuatro condiciones | R̂ = 117 con `random` (empate con 97 y 107) y R̂ = 99 con `mixto` |

---

## 4. IQL

| Decisión | Motivo | Verificación |
|---|---|---|
| Codificador GRU del historial; **una red independiente para V, Q y π**, cada una con su codificador | Que cada pérdida entrene solo su red | Test de gradientes separados |
| Recompensa centrada (r − 3)/2 | Fijar la escala de las ventajas y, con ella, el efecto de β | Q medio con γ = 0 igual a la recompensa media centrada (0,107 con `random`, 0,365 con `mixto`) |
| Último paso terminal; red objetivo Q̄ con Polyak 0,005 en cada paso; pesos de AWR truncados en 100 | Definición estándar de IQL; evitar pesos explosivos | Test de paso terminal; fracción truncada ≈ 4 % con β = 10 |
| Barrido γ ∈ {0; 0,9} × τ ∈ {0,7; 0,9} × β ∈ {3; 10}, eligiendo por el normalizado de π en validación; se conserva la mejor con γ = 0,9 | Elegir con el protocolo y no con las pérdidas (L_π sube aunque π no empeore); comparar γ = 0 con γ > 0 como pide la consigna | Elegidas: τ = 0,7 y β = 10 para los dos γ (`resultados.md`, Tabla 4) |
| Evaluar π y el máximo de Q | Comparación pedida por la consigna | Tablas 1 y 3 de `resultados.md` |
| Se guarda el último checkpoint | Las pérdidas de IQL no miden la calidad de la política | — |
| Hiperparámetros de IQL para `mixto` tomados del barrido con `random` (`--hp-de random`) | Aislar el efecto de la calidad de los logs | Declarado como límite en `reporte.md` |
| Recorte de la norma del gradiente **por red** (desde el 01/12/2026) | Corrección de un error (ver sección 7) | Test nuevo: con γ = 0, Q no depende de τ ni de β |

---

## 5. Evaluación

| Decisión | Motivo | Verificación |
|---|---|---|
| Protocolo común sin modificar; cuatro condiciones (grupo visible u oculto × warm-up 0 o 5) | Lo exige la consigna; warm-up 5 se reporta aparte porque no es cold-start | — |
| Evaluador por lotes para DT e IQL (`evaluar_lotes.py`); las líneas base siguen con `protocolo.evaluar.evaluate` | La evaluación de a una sesión tardaba ≈ 120 s (DT) y ≈ 50 s (IQL) por condición en CPU; por lotes, ≈ 19 s y ≈ 3 s | Tests de equivalencia: exacta con líneas base; con DT e IQL, mismas recomendaciones y retornos |
| 3 semillas de entrenamiento × 3 semillas de sesión; se reporta el desvío entre semillas de entrenamiento por separado del IC 95 % por usuario | Separar la variabilidad del entrenamiento de la de la evaluación, como pide la consigna | Formato de todas las tablas de `resultados.md` |
| Return conditioning: en test, el barrido completo de retornos solo con logs `random` (`--no-rc` con `mixto`) | Costo; con `mixto` se evalúa en test solo el retorno elegido | Tablas 2 y 2b de `resultados.md` |
| IC por usuario del return conditioning calculado aparte, desde `sesiones.csv` | `return_conditioning.csv` solo trae el desvío entre semillas | Mismo método que el protocolo (reproduce el IC de la tabla final para R̂ = 117) |

---

## 6. Proceso e infraestructura

| Decisión | Motivo |
|---|---|
| Código propio en el paquete `modelos/`, separado de `protocolo/` | No modificar el protocolo común; poder empaquetarlo |
| Ejecución en Google Colab con GPU (Tesla T4) | En CPU, el total estimado era de 10–16 h; en GPU, ≈ 70–75 min |
| Código entregado como `modelos.zip` (`python -m modelos.empaquetar`), descomprimido en `2026/tp` junto al repositorio del TP clonado | Separar el código propio del repositorio del TP. Primero se descargaba de un repositorio del grupo; después se sube a la notebook, que es lo que se entrega |
| Resultados en Google Drive (`TP_OUTPUTS`); los pasos reutilizan checkpoints y evaluaciones existentes | Sobrevivir a desconexiones de Colab y retomar sin repetir trabajo. Consecuencia: para volver a correr hay que usar una carpeta vacía |
| Salida de cada comando también en `ejecucion.log` | Registrar tiempos y qué se entrenó o reutilizó |
| Reporte dividido en `reporte.md` (interpretación), `resultados.md` (tablas, observaciones y curvas), `exploracion.md`, `metricas.md`, `reproducibilidad.md` y esta bitácora; figuras en un ZIP aparte | Cumplir el límite de 4–6 páginas sin perder el detalle |

---

## 7. Errores detectados y correcciones

| Fecha | Problema | Cómo se detectó | Corrección |
|---|---|---|---|
| antes del 24/11 | Paso de entrenamiento del DT muy lento en CPU (≈ 1,85 s) | Perfilado del paso | Dropout 0 (≈ 0,65 s por paso) |
| antes del 24/11 | Evaluación de a una sesión demasiado lenta para todas las condiciones y semillas | Medición de tiempos | Evaluador por lotes, con tests de equivalencia |
| 01/12/2026 | En IQL, `clip_grad_norm_` se aplicaba sobre V, Q y π juntos: con β = 10, el gradiente de π achicaba el de Q y Q dependía de β | En la Tabla 4, con γ = 0 el máximo de Q daba valores distintos con β = 10, aunque su objetivo (solo r) no depende de τ ni de β | Recorte por red; test que lo verifica (falla con el código anterior y pasa con el nuevo); corrida completa desde cero. El DT y las líneas base dieron idéntico; cambiaron solo las cifras de IQL; la selección de hiperparámetros no cambió |
| durante la redacción | Afirmaciones del reporte que no coincidían con los datos (por ejemplo, que las métricas secundarias ordenaban igual que el normalizado, o atribuir a "ruido de la GPU" lo que era el error anterior) | Revisión de cada cifra contra los CSV de resultados | Texto corregido en `reporte.md` y `resultados.md` |

---

## 8. Verificaciones

- **Tests:** 54 en `modelos/tests` y `protocolo/tests`, todos aprobados con el código corregido. Cubren no fuga y alineación del DT, expectil, gradientes separados, paso terminal, equivalencia del evaluador por lotes y que Q no dependa de τ ni de β con γ = 0.
- **Líneas base** iguales a los valores de referencia de `protocolo/PROTOCOLO.md`.
- **Corridas 24/11 y 01/12:** el DT y las líneas base dieron exactamente lo mismo, así que esa parte es reproducible.
- **Cifras de `reporte.md` y `resultados.md`** contrastadas con los CSV y tablas de la corrida del 01/12/2026.
