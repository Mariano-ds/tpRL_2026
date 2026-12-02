# Resultados — TP Decision Transformer e IQL

Tablas y curvas de resultados que acompañan a `reporte.md`. Dataset Netflix, evaluación con el protocolo común en test (salvo la Tabla 4, en validación).

- **Formato:** los modelos se reportan como media ± desvío entre 3 semillas de entrenamiento. El IC 95 % por usuario se indica en cada tabla, por separado. Las líneas base son deterministas o no dependen del entrenamiento, así que no tienen desvío entre semillas.
- **Políticas:** DT con el retorno pedido elegido en val (R̂ = 117 con logs `random`, R̂ = 99 con `mixto`). IQL con τ = 0,7 y β = 10, γ ∈ {0; 0,9}, evaluado con π y con el máximo de Q.
- **Corrida:** 01/12/2026, con el código corregido (recorte de gradientes por red en IQL; ver `reproducibilidad.md`). El DT y las líneas base dan exactamente lo mismo que en la corrida anterior; cambian solo los resultados de IQL.
- **Fuente:** los archivos de `TP_OUTPUTS/netflix_<logs>/` que genera la notebook. La evaluación en test sale de las celdas 5 y 6 (`final/test/seed<k>/sesiones.csv`); las tablas, gráficos y curvas, de la celda 7 (`final/tabla_*.md`, `final/tabla_por_grupo.csv`, `final/return_conditioning*.csv`, `curvas.png`); la selección en validación (Tabla 4), de las celdas 2 y 3. El IC por usuario del return conditioning (Tabla 2) no lo genera ninguna celda: se calculó aparte desde `sesiones.csv`. El detalle de cada celda está en `reproducibilidad.md`.

---

## 1. Logs `random` (originales)

**Tabla 1. Logs `random`, normalizado.** Los modelos se reportan como media ± desvío entre 3 semillas de entrenamiento. El IC 95 % por usuario es ±0,005–0,006 en todas las celdas.

| Política | Visible | Oculto | Warm-up 5, vis. | Warm-up 5, oc. |
|---|---:|---:|---:|---:|
| `random` | −0,002 | −0,002 | 0,003 | 0,003 |
| `popularity` | −0,058 | −0,058 | −0,117 | −0,117 |
| `item_mean` | 0,689 | 0,689 | 0,705 | 0,705 |
| `group_mean` | **0,742** | 0,689 | **0,749** | 0,705 |
| `group_posterior` | **0,742** | **0,707** | **0,749** | **0,729** |
| DT (R̂ = 117) | 0,683 ± 0,002 | 0,676 ± 0,011 | 0,700 ± 0,002 | 0,695 ± 0,002 |
| IQL π, γ = 0 | 0,704 ± 0,006 | 0,653 ± 0,010 | 0,708 ± 0,005 | 0,693 ± 0,004 |
| IQL máx. Q, γ = 0 | 0,728 ± 0,002 | 0,683 ± 0,004 | 0,737 ± 0,003 | 0,701 ± 0,003 |
| IQL π, γ = 0,9 | 0,703 ± 0,004 | 0,645 ± 0,009 | 0,707 ± 0,004 | 0,675 ± 0,004 |
| IQL máx. Q, γ = 0,9 | 0,701 ± 0,006 | 0,652 ± 0,012 | 0,713 ± 0,004 | 0,679 ± 0,009 |

**Tabla 1b. Métricas secundarias, logs `random`, warm-up 0** (media ± desvío entre semillas; IC por usuario ±0,006–0,009). El NDCG@10 se mide solo en el primer paso: es un ranking estático y no depende del feedback de la sesión.

| Política | Hit rate, vis. | Hit rate, oc. | NDCG@10, vis. | NDCG@10, oc. |
|---|---:|---:|---:|---:|
| `random` | 0,459 | 0,459 | 0,459 | 0,459 |
| `popularity` | 0,429 | 0,429 | 0,412 | 0,412 |
| `item_mean` | 0,894 | 0,894 | 0,924 | 0,924 |
| `group_mean` | **0,918** | 0,894 | **0,936** | 0,924 |
| `group_posterior` | **0,918** | **0,896** | **0,936** | **0,924** |
| DT | 0,886 ± 0,002 | 0,882 ± 0,006 | 0,915 ± 0,004 | 0,880 ± 0,039 |
| IQL π, γ = 0 | 0,887 ± 0,002 | 0,855 ± 0,009 | 0,888 ± 0,001 | 0,895 ± 0,004 |
| IQL máx. Q, γ = 0 | 0,914 ± 0,001 | 0,882 ± 0,004 | 0,930 ± 0,001 | 0,920 ± 0,002 |
| IQL π, γ = 0,9 | 0,891 ± 0,006 | 0,853 ± 0,008 | 0,889 ± 0,003 | 0,848 ± 0,008 |
| IQL máx. Q, γ = 0,9 | 0,903 ± 0,005 | 0,862 ± 0,007 | 0,916 ± 0,005 | 0,910 ± 0,011 |

**Observaciones de las Tablas 1 y 1b** (interpretación en `reporte.md`, sección 5).

- **Líneas base.** `group_posterior` es la mejor política en las cuatro condiciones; con grupo visible empata con `group_mean`. `popularity` queda por debajo del azar: −0,058 (IC ±0,007) sin warm-up y −0,117 con warm-up 5.
- **DT.** Visible 0,683 y oculto 0,676. Frente a `item_mean` la diferencia es −0,006, del orden del IC por usuario (±0,005).
- **IQL.** El máximo de Q con γ = 0 es el mejor modelo en las cuatro condiciones: a 0,014 de `group_mean` con grupo visible, y por encima del DT con grupo oculto (0,683 frente a 0,676 sin warm-up; 0,701 frente a 0,695 con warm-up 5). Supera a π con γ = 0 en las cuatro condiciones. π con γ = 0 supera a `item_mean` por 0,015 con grupo visible y queda 0,036 por debajo con grupo oculto.
- **Grupo oculto.** Ningún modelo supera a `item_mean` (0,689 sin warm-up y 0,705 con warm-up 5) ni a `group_posterior` (0,707 y 0,729).
- **γ = 0 frente a γ = 0,9.**
  - Con π: con grupo visible, con o sin warm-up, la diferencia es ≤ 0,001. Con grupo oculto, γ = 0 rinde 0,008 más sin warm-up (dentro de la dispersión entre semillas) y 0,018 más con warm-up 5 (por encima). γ = 0,9 no rinde más en ninguna condición.
  - Con el máximo de Q: γ = 0,9 rinde entre 0,022 y 0,031 menos en las cuatro condiciones, y su desvío entre semillas llega a 0,012.
- **Métricas secundarias (Tabla 1b).** Ordenan igual que el normalizado en los extremos (`group_mean` y `group_posterior` arriba, `popularity` abajo), pero no en el medio. Con grupo visible, IQL π supera a `item_mean` en normalizado y queda por debajo en hit rate (0,887 frente a 0,894) y en NDCG@10 (0,888 frente a 0,924). El NDCG@10 del DT con grupo oculto tiene el mayor desvío entre semillas de la tabla (±0,039).

**Tabla 1c. Normalizado por grupo, logs `random`, warm-up 0** (media de 3 semillas). Cada grupo tiene 200 usuarios, así que el IC por usuario es más ancho que en el agregado: de ±0,007 a ±0,019. El desvío entre semillas de los modelos es ≤ 0,016 con grupo visible y ≤ 0,027 con grupo oculto. Diferencias menores a ≈ 0,02 entre celdas no son concluyentes. Fuente: `final/tabla_por_grupo.csv`.

| Política | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Grupo visible* | | | | | | | | |
| `item_mean` | 0,772 | 0,714 | 0,637 | 0,647 | 0,714 | 0,735 | 0,697 | 0,593 |
| `group_mean` | **0,793** | **0,767** | **0,679** | **0,683** | **0,854** | **0,780** | **0,767** | **0,616** |
| DT | 0,771 | 0,722 | 0,635 | 0,632 | 0,700 | 0,725 | 0,701 | 0,575 |
| IQL π, γ = 0 | 0,788 | 0,757 | 0,666 | 0,631 | 0,828 | 0,692 | 0,735 | 0,534 |
| IQL máx. Q, γ = 0 | 0,778 | 0,758 | 0,675 | 0,677 | 0,801 | 0,772 | 0,753 | 0,612 |
| *Grupo oculto* | | | | | | | | |
| `item_mean` | **0,772** | 0,714 | 0,637 | 0,647 | 0,714 | **0,735** | 0,697 | 0,593 |
| `group_posterior` | 0,769 | **0,728** | **0,638** | **0,651** | 0,801 | 0,734 | **0,727** | **0,605** |
| DT | 0,757 | 0,707 | 0,636 | 0,625 | 0,697 | 0,720 | 0,694 | 0,574 |
| IQL π, γ = 0 | 0,716 | 0,682 | 0,615 | 0,589 | **0,808** | 0,625 | 0,651 | 0,540 |
| IQL máx. Q, γ = 0 | 0,746 | 0,704 | 0,642 | 0,629 | 0,757 | 0,707 | 0,698 | 0,578 |

**Observaciones de la Tabla 1c** (interpretación en `reporte.md`, sección 5).

- **Ganancia de personalizar:** `group_mean` supera a `item_mean` entre 0,02 (grupos 0 y 7) y 0,14 (grupo 4).
- **DT:** difiere de `item_mean` entre −0,018 y +0,008 según el grupo, y queda por debajo de `group_mean` en todos.
- **Máximo de Q con γ = 0:** queda a ≤ 0,015 de `group_mean` en siete grupos; en el grupo 4, a 0,053.
- **π con γ = 0, grupo visible:** es el mejor modelo en los grupos 4 y 0, y el peor en los grupos 5 (por debajo de `item_mean`) y 7.
- **Grupo oculto:** en el grupo 4, π supera a `group_posterior` (0,808 frente a 0,801). En los otros siete grupos queda entre 0,02 y 0,11 por debajo de `item_mean`. El máximo de Q muestra el mismo patrón, más atenuado: +0,04 sobre `item_mean` en el grupo 4 y −0,03 en el grupo 5.

---

## 2. Return conditioning del DT (logs `random`)

**Tabla 2. Retorno obtenido frente a pedido (test, warm-up 0, media de 3 semillas).**

| Pedido | 46 | 57 | 65 | 73 | 81 | 89 | 97 (máx.) | 107 | 117 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Obtenido, visible | 47,9 | 57,5 | 65,0 | 72,8 | 80,1 | 86,0 | 88,1 | 88,2 | 88,2 |
| Obtenido, oculto | 49,4 | 58,2 | 65,2 | 72,2 | 79,0 | 84,6 | 87,4 | 87,9 | 88,0 |
| IC 95 % por usuario, visible | ±0,24 | ±0,10 | ±0,06 | ±0,07 | ±0,13 | ±0,24 | ±0,32 | ±0,32 | ±0,33 |
| Desvío entre semillas, visible | 0,13 | 0,08 | 0,05 | 0,09 | 0,11 | 0,10 | 0,11 | 0,09 | 0,08 |
| Normalizado, visible | −0,61 | −0,34 | −0,11 | 0,14 | 0,38 | 0,59 | 0,68 | 0,68 | 0,68 |
| Normalizado, oculto | −0,54 | −0,30 | −0,09 | 0,13 | 0,36 | 0,55 | 0,66 | 0,67 | 0,68 |
| Obtenido con warm-up 5, visible (`full_return`) | 49,4 | 58,1 | 65,1 | 72,2 | 78,5 | 81,9 | 82,7 | 82,7 | 82,7 |

**Tabla 2b. Retorno obtenido por grupo, grupo visible, warm-up 0** (media de 3 semillas; fuente: `return_conditioning_por_grupo.csv`).

| Pedido | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 46 | 46,9 | 45,7 | 46,0 | 46,2 | **59,6** | 46,1 | 45,9 | 46,5 |
| 57 | 56,9 | 56,9 | 57,0 | 57,1 | **60,8** | 57,0 | 56,9 | 57,4 |
| 65 | 64,9 | 64,7 | 64,9 | 65,0 | 65,6 | 65,0 | 64,8 | 65,3 |
| 73 | 72,8 | 72,6 | 72,9 | 73,0 | 73,2 | 72,9 | 72,7 | 72,3 |
| 81 | 80,7 | 80,7 | 81,0 | 80,4 | 81,0 | 80,8 | 80,7 | **75,4** |
| 89 | 88,7 | 88,7 | 86,4 | 83,9 | 88,8 | 87,5 | 88,2 | 75,6 |
| 97 | 94,2 | 91,2 | 86,6 | 84,1 | 94,5 | 89,0 | 90,0 | 75,6 |
| 117 | 94,4 | 91,0 | 86,3 | 84,1 | 94,9 | 89,1 | 90,1 | 75,5 |

**Figura 1. Retorno obtenido frente a pedido, agregado y por grupo** (diagonal, banda del soporte de train entre p1 y el máximo, y retorno elegido en val).

![Return conditioning agregado](figuras/rc_random.png)
![Return conditioning por grupo](figuras/rc_random_por_grupo.png)

**Observaciones de las Tablas 2 y 2b y de la Figura 1** (interpretación en `reporte.md`, sección 6).

- **Retornos pedidos.** Salen de `targets_barrido` (`modelos/experimentos.py`) a partir del soporte de retornos de train (`train_return_support` en `barridos/dt/elegido.json`): percentiles 10 a 99, el máximo (97) y máximo + 10 y + 20. Como los ratings son enteros, los valores son exactos. El mínimo de train es 26 y el percentil 1, 35.
- **Agregado, grupo visible.** Entre 46 y 81 el retorno obtenido queda a menos de 2 puntos del pedido. Con 89 se obtiene 86,0, y desde 97 el retorno se estanca en ≈ 88. Con R̂ = 46 el normalizado es −0,61.
- **Grupo oculto.** Con retornos bajos queda por encima del pedido (49,4 al pedir 46). El desvío entre semillas llega a 0,50 puntos (R̂ = 97); el IC por usuario es similar al de grupo visible.
- **Incertidumbre.** El desvío entre semillas es ≤ 0,5 puntos y el IC por usuario ≤ ±0,33 en todas las celdas. El IC es mínimo en el centro del soporte (±0,06 con R̂ = 65) y crece hacia los extremos. Se calculó desde `sesiones.csv`, porque `return_conditioning.csv` solo trae el desvío entre semillas.
- **Warm-up 5 (`full_return`).** Entre 46 y 73 queda a ≤ 3,4 puntos del pedido; el techo baja a 82,7.
- **Por grupo (Tabla 2b), grupo visible.**
  - Techo (fila 117): de 94,9 (grupo 4) a 75,5 (grupo 7). El orden sigue la generosidad de los grupos (`exploracion.md`), salvo el grupo 5, que supera al 2.
  - El grupo 7 se aparta de la diagonal en 81 (75,4) y queda plano.
  - El grupo 4 tiene piso: 59,6 al pedir 46 y 60,8 al pedir 57.
  - Los demás grupos quedan a menos de 1 punto de la diagonal entre 46 y 81.
  - En normalizado, el techo de cada grupo (DT en la Tabla 1c) queda por debajo de `group_mean`.
- **Por grupo, grupo oculto.** El patrón es el mismo, más suave: el piso del grupo 4 sube a 62,5 y el grupo 7 se curva desde 73.
- **Logs `mixto`** (solo en validación; en test se evaluó únicamente el retorno elegido). Con R̂ = 57, el normalizado en val es −0,25 con grupo visible y 0,15 con grupo oculto.


---

## 3. Logs `mixto`

**Tabla 3. Logs `mixto`, normalizado en test** (mismo formato que la Tabla 1, que tiene los valores con logs `random`). Media ± desvío entre 3 semillas de entrenamiento; IC por usuario ±0,004–0,006 en todas las celdas.

| Política | Visible | Oculto | Warm-up 5, vis. | Warm-up 5, oc. |
|---|---:|---:|---:|---:|
| `popularity` | 0,688 | 0,688 | 0,704 | 0,704 |
| `item_mean` | 0,672 | 0,672 | 0,695 | 0,695 |
| `group_mean` | **0,741** | 0,672 | **0,750** | 0,695 |
| `group_posterior` | **0,741** | **0,705** | **0,750** | **0,727** |
| `sistema_anterior_eps0` | 0,593 | 0,542 | 0,595 | 0,546 |
| DT (R̂ = 99) | 0,729 ± 0,002 | 0,683 ± 0,006 | 0,740 ± 0,003 | 0,694 ± 0,006 |
| IQL π, γ = 0 | 0,736 ± 0,001 | 0,656 ± 0,005 | 0,746 ± 0,001 | 0,702 ± 0,004 |
| IQL máx. Q, γ = 0 | 0,731 ± 0,005 | 0,656 ± 0,023 | 0,741 ± 0,005 | 0,683 ± 0,013 |
| IQL π, γ = 0,9 | 0,737 ± 0,001 | 0,667 ± 0,007 | 0,744 ± 0,003 | 0,701 ± 0,005 |
| IQL máx. Q, γ = 0,9 | 0,712 ± 0,007 | **0,574 ± 0,022** | 0,726 ± 0,005 | 0,645 ± 0,017 |

**Observaciones de la Tabla 3** (interpretación en `reporte.md`, sección 7). Las comparaciones con logs `random` se hacen contra la Tabla 1.

- **Cambios respecto de logs `random`, grupo visible:** `popularity` pasa de −0,058 a 0,688; `item_mean` baja 0,017; `group_mean` casi no cambia; el DT sube 0,046 e IQL π con γ = 0, 0,032. Las dos π de IQL (0,736 y 0,737) superan al DT por 0,007–0,008 (más que la dispersión entre semillas) y quedan a 0,004–0,005 de `group_mean`, dentro del IC.
- **Frente al sistema anterior:** el DT y las variantes de π lo superan por 0,11 o más en todas las condiciones. El margen más chico es el del máximo de Q con γ = 0,9 y grupo oculto: 0,03. Todas las líneas base, salvo `random`, también lo superan.
- **Máximo de Q con grupo oculto:** con γ = 0,9 cae a 0,574 (±0,022); con γ = 0, a 0,656, con el mayor desvío entre semillas de la tabla (±0,023).
- **Con warm-up 5:**
  - Con grupo visible, el orden de las políticas es el mismo que sin warm-up, salvo que las dos π intercambian lugares (diferencia ≤ 0,002). IQL π sigue a 0,004 de `group_mean`.
  - Con grupo oculto, el orden cambia: sin warm-up el DT es el mejor modelo; con warm-up 5 lo pasan las dos π de IQL. π con γ = 0 mejora +0,046 con el warm-up y el DT +0,011. π empata con `popularity`, y `group_posterior` sigue arriba.
  - El máximo de Q con γ = 0,9 y grupo oculto sube +0,071, pero sigue por debajo de las demás variantes y de `item_mean`.
- **Frente a `item_mean` con grupo oculto:** sin warm-up la supera solo el DT; con warm-up 5, las dos π. Con logs `random` ningún modelo la supera (Tabla 1). Ningún modelo supera a `group_posterior`.
- **Entre datasets** (valores de referencia de `protocolo/PROTOCOLO.md`, logs `random`): `item_mean` da 0,69 en Netflix y 0,42 en Goodreads; `group_mean` con grupo visible, 0,74 y 0,49; `popularity`, −0,06 y 0,04. En Netflix, con el preset `experto`, `item_mean` cae a 0,44 y `popularity` se mantiene en 0,69. Para comparar `mixto` entre datasets habría que correr las líneas base en Goodreads: `python -m protocolo.evaluar --dataset goodreads --logs mixto`.

---

## 4. Selección en validación

**Tabla 4. Barrido de IQL en validación** (semilla 0; promedio del normalizado en las cuatro condiciones, con π y con el máximo de Q). En negrita, la configuración elegida.

| γ | τ | β | π | máx. Q |
|---:|---:|---:|---:|---:|
| 0 | 0,7 | 3 | 0,606 | 0,617 |
| **0** | **0,7** | **10** | **0,609** | 0,617 |
| 0 | 0,9 | 3 | 0,605 | 0,617 |
| 0 | 0,9 | 10 | 0,605 | 0,617 |
| 0,9 | 0,7 | 3 | 0,605 | 0,604 |
| 0,9 | 0,7 | 10 | 0,609 | 0,604 |
| 0,9 | 0,9 | 3 | 0,605 | 0,601 |
| 0,9 | 0,9 | 10 | 0,604 | 0,601 |

DT: el retorno pedido se eligió con el mismo criterio. Con logs `random` ganó R̂ = 117 (0,566), en empate práctico con 107 (0,566) y 97 (0,564). Con logs `mixto` ganó R̂ = 99, el máximo de train con esos logs.

**Observaciones de la Tabla 4** (interpretación en `reporte.md`, sección 4.2).

- **π:** el rango entre configuraciones es 0,005; la mejor es τ = 0,7 y β = 10, con γ = 0 y con γ = 0,9 (0,609). Con β = 3, los valores son iguales a los de la corrida anterior al arreglo del código (o difieren en menos de 0,0001).
- **Máximo de Q con γ = 0:** las cuatro configuraciones dan exactamente el mismo valor (0,617).
- **Máximo de Q con γ = 0,9:** depende de τ (0,604 con τ = 0,7 y 0,601 con τ = 0,9), pero no de β: las filas con β = 3 y β = 10 dan lo mismo.
- **Pesos de AWR** (de las curvas): con β = 3, peso medio ≈ 1,2 y sin truncados. Con β = 10, el peso medio sube de 1,4 a 9,4 durante el entrenamiento y ≈ 4 % de los pesos se truncan en w_max = 100. L_π sube de 8,6 a 48.
- **Antes del arreglo** (corrida del 24/11/2026), con γ = 0 las filas con β = 10 daban valores distintos entre sí y de los de β = 3 (0,614–0,616 frente a 0,617).

---

## 5. Curvas de entrenamiento

Semilla 0, sin recortes. Las semillas 1 y 2 están en Drive (`netflix_<logs>/<modelo>/<config>/seed<k>/curvas.png`) y son casi idénticas.

**Figura 2. DT, logs `random` y `mixto`** (cross-entropy y accuracy de train y val por época).

![Curvas del DT, logs random](figuras/curvas_dt_random_seed0.png)
![Curvas del DT, logs mixto](figuras/curvas_dt_mixto_seed0.png)

**Observaciones de la Figura 2** (interpretación en `reporte.md`, sección 3.2).

- **Logs `random`:** durante las cuatro primeras épocas la CE queda en log(752) ≈ 6,62. Baja en las épocas 5–6 y, desde la 7, la de val queda plana en 6,588 mientras la de train sigue bajando (6,577). El checkpoint elegido es el de la época 8, 9 o 10 según la semilla; entre esas épocas, la CE de val difiere en menos de 0,001. La accuracy de val es ≈ 0,18 % (azar: 0,13 %).
- **Logs `mixto`:** la CE de val baja de 6,33 a 6,141 en las tres semillas, casi 0,5 nats por debajo de log(752): una perplejidad de ≈ 465 ítems en lugar de 752. La accuracy de val es ≈ 0,7 %.


**Figura 3. IQL** (de izquierda a derecha: L_V, L_Q, L_π, NLL de behavior cloning, media y desvío de la ventaja, peso medio de AWR, fracción truncada, V medio y Q medio). γ = 0 y γ = 0,9 con logs `random`, y γ = 0,9 con logs `mixto`.

![Curvas de IQL, γ = 0, logs random](figuras/curvas_iql_g0_random_seed0.png)
![Curvas de IQL, γ = 0,9, logs random](figuras/curvas_iql_g09_random_seed0.png)
![Curvas de IQL, γ = 0,9, logs mixto](figuras/curvas_iql_g09_mixto_seed0.png)

**Observaciones de la Figura 3** (interpretación en `reporte.md`, sección 4.2).

- **γ = 0:** todo se estabiliza hacia la época 4. Q medio queda en 0,107 = (3,215 − 3)/2, la recompensa media centrada de los logs `random`; con `mixto`, en 0,365 = (3,73 − 3)/2.
- **γ = 0,9:** Q y V medios siguen subiendo en la época 10: Q medio va de 0,16 a 1,21 con logs `random` y llega a 2,59 con `mixto`. La L_Q de train crece (0,26 → 0,36) y la de val baja levemente. Como referencia, la suma descontada con γ = 0,9 de la recompensa media centrada de `random`, sobre los pasos que faltan, da en promedio ≈ 0,65. Las curvas son prácticamente iguales a las de la corrida anterior al arreglo: la falta de convergencia no se debía al recorte de gradientes.
