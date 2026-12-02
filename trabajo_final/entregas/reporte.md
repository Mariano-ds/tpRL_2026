# Decision Transformer e IQL para recomendaciones — Reporte del TP

**Diplomatura en Ciencia de Datos 2026 · Optativa Aprendizaje por Refuerzo**
**Grupo:** Juliana LESCANO, Mariano BAGGINI y Gonzalo PEREZ PAINA
**Profesores:** Jorge Palombarini y Juan Barsce
Dataset: Netflix (752 ítems, 8 grupos)

---

## 0. Resumen

Se entrenaron un Decision Transformer (DT) y un Implicit Q-Learning (IQL) con los logs de Netflix y se evaluaron con el protocolo común de sesiones simuladas de 20 pasos, en cuatro condiciones (grupo visible u oculto, con warm-up 0 o 5). Cada modelo final se entrenó con 3 semillas.

- **Logs originales (aleatorios).** Ningún modelo supera a `group_mean` ni a `group_posterior`. El DT empata con `item_mean` y casi no distingue entre grupo visible y oculto: no personaliza. IQL sí personaliza, y su mejor variante es el **máximo de Q con γ = 0**, que supera a π.
- **Return conditioning.** El DT sigue al retorno pedido casi sobre la diagonal hasta unos 80 y después se satura, aunque se le pidan valores fuera del soporte de train. Cada grupo tiene su propio techo y, a veces, su propio piso.
- **Logs `mixto`.** Con grupo visible mejoran el DT e IQL π, que queda empatado con `group_mean`. Todas las variantes superan al sistema que generó los datos, algo que también logra `popularity`. El sesgo de selección cambia las líneas base, y el máximo de Q con γ = 0,9 colapsa con grupo oculto, un síntoma típico de error de extrapolación.
- **γ = 0 frente a γ = 0,9.** γ > 0 no aporta en ninguna condición: en este generador no hay valor secuencial que aprender.
- **Corrección.** Un error en el recorte de gradientes de IQL, detectado en el barrido de validación, se corrigió y se volvieron a correr todos los experimentos. Los resultados de este reporte son los de la corrida corregida (sección 4.2).

---

## 1. Datos y formulación del problema

### 1.1 Datos

- **Train:** 16.000 usuarios sintéticos (2.000 por grupo). Cada uno tiene entre 25 y 200 ítems valorados (ratings enteros de 1 a 5), en el orden registrado. Los logs originales provienen de una **política de registro uniforme**.
- **Test:** 1.600 usuarios nuevos (200 por grupo), con rating para los 752 ítems. El orden de los IDs es el del catálogo, **no un orden de consumo**, así que predecir "el siguiente ID" no mide nada.
- **Grupos:** μ y σ por grupo e ítem del generador (`groups/*.csv`). Se usaron solo para análisis, nunca dentro de una política.
- **Particiones:** `split_by_user` separa 90 % de los usuarios de train para ajustar y 10 % para validación, por usuario, estratificado por grupo y con semilla 0. Test se usó una sola vez, para la tabla final.

### 1.2 Exploración

El detalle está en `exploracion.md`. Los datos que se usan en el resto del reporte son estos:
- **La política de registro no informa sobre la calidad.** El rating medio es constante a lo largo de la trayectoria, y la correlación entre la frecuencia de un ítem y su rating medio es −0,04.
- **Los grupos difieren en escala.** El rating medio va de 2,12 (grupo 7) a 4,16 (grupo 4). El orden de generosidad es 4 > 0 > 1 ≈ 6 > 2 > 5 ≈ 3 > 7.
- **Los grupos difieren en gustos.** La correlación entre los ratings medios por ítem de cada par de grupos es siempre positiva pero moderada (de 0,33 a 0,81). Hay dos bloques de grupos parecidos, {0, 1, 3} y {0, 2, 4, 6}, y el grupo 0 hace de puente entre ellos. Los grupos 5 y 7 son los más distintos.

**Conclusiones que se usan después:**
1. Con logs uniformes, la frecuencia de un ítem no informa sobre su calidad, y las acciones registradas no dependen del grupo.
2. El rating depende solo del grupo y del ítem, no del orden ni del historial. El único valor secuencial es la información que se gana sobre el grupo.
3. Los grupos difieren en escala y en gustos. Conocer el grupo es saber casi todo lo que se puede saber del usuario. El retorno crudo depende mucho del grupo, lo que justifica la métrica normalizada.

### 1.3 Episodios y retorno pendiente

Las trayectorias de cada usuario se cortan en **episodios de 20 pasos consecutivos** (`make_episodes`). Los ítems sobrantes se descartan. El retorno pendiente R̂_t = r_t + … + r_19 se calcula **dentro del episodio**, así que su escala (20–100) coincide con la de una sesión evaluada.

El retorno medio de un episodio de train es 64,3 con logs `random` y 74,6 con `mixto` (valores del protocolo).

### 1.4 MDP

| Elemento | Definición |
|---|---|
| Estado s_t | grupo (o "desconocido"), ítems mostrados y ratings revelados hasta t−1, paso t |
| Acción a_t | ítem del catálogo todavía no mostrado en la sesión |
| Recompensa r_t | rating de a_t, revelado después de mostrarlo |
| Transición | se agrega (a_t, r_t) al historial |
| Horizonte | 20 pasos; el último es terminal |
| Descuento γ | DT: no usa γ. IQL: γ ∈ {0; 0,9}. El retorno evaluado es la suma sin descontar |

El estado no es el usuario, que no se observa. Es lo que la política sabe de él en ese momento.

Qué necesita cada modelo:
- **DT:** la secuencia (R̂, s, a) de los pasos previos.
- **IQL:** un codificador del historial que devuelve T+1 estados, porque el objetivo del paso t usa V(s_{t+1}).

---

## 2. Protocolo de evaluación y líneas base

Se usó sin cambios el protocolo de `protocolo/`. En cada uno de los 20 pasos, la política devuelve un puntaje por ítem. El protocolo descarta lo ya mostrado, elige el ítem de mayor puntaje (con desempate al azar y semilla fija) y revela recién entonces su rating. La política nunca accede a los ratings ocultos.

**Condiciones:**

| Condición | Qué sabe la política al empezar | Qué mide |
|---|---|---|
| Grupo visible, warm-up 0 | el grupo | personalización por segmento |
| Grupo oculto, warm-up 0 | nada (cold-start estricto) | adaptación solo con el feedback de la sesión |
| Warm-up 5 (visible u oculto) | 5 ítems al azar con sus ratings | uso de un historial inicial; no es cold-start |

Con warm-up, las métricas cuentan solo los 15 pasos que decide la política.

**Métricas:**
- **Principal:** retorno normalizado entre el azar (0) y el oráculo (1).
- **Secundarias:** hit rate (fracción de ratings ≥ 4) y NDCG@10 del primer paso (ranking estático).

**Incertidumbre.** Cada usuario se evalúa con 3 semillas de sesión, y el IC 95 % se calcula con n = usuarios. Aparte se reporta la **dispersión entre 3 semillas de entrenamiento**. Las dos se muestran por separado.

**Validación.** Sirvió para elegir el retorno pedido al DT y τ, β y γ de IQL. El catálogo de cada sesión de validación se restringe a los ítems de ese usuario, así que sus números no se comparan con los de test.

**Líneas base:**

| Línea base | Qué hace | Por qué se incluye |
|---|---|---|
| `random` | elige al azar; es la política de registro | define el 0 del normalizado |
| `popularity` | ordena por frecuencia en los logs | mide si alcanza con imitar lo que más se mostró |
| `item_mean` | ordena por rating medio del ítem | el mejor ranking igual para todos |
| `group_mean` | rating medio en el grupo, si es visible | personalización por segmento |
| `group_posterior` | infiere el grupo con los ratings observados | adaptación explícita durante la sesión |
| `sistema_anterior_eps0` | solo con logs `mixto`: el sistema que generó los logs, sin exploración | referencia de la política de registro |

---

## 3. Decision Transformer

### 3.1 Representación y alineación

Implementación en `modelos/dt.py`: un DT clásico con tokens intercalados.

**Tokens del paso t** (de dimensión d_model = 128):

| Token | Representación |
|---|---|
| R̂_t | R̂_t / 100 → capa lineal (1 → d) |
| s_t | embedding del grupo (9 entradas: 8 grupos + "desconocido") + capa lineal sobre [rating del paso anterior centrado como (r − 3)/2, indicador de que existe rating previo] |
| a_t | embedding del ítem (n_items + 1 entradas: la última es el relleno del a_t que todavía no existe al recomendar) |

- A cada token se le suma un embedding del paso t (el mismo para los tres tokens del paso) y uno del tipo de token. Después viene LayerNorm (la capa de dropout existe, pero con p = 0 no actúa; ver abajo).
- **Qué va en s_t y por qué.** El estado es mínimo: el grupo y el rating que se acaba de revelar. El resto del historial (los ítems previos) el transformer lo ve en los tokens a_<t. s_t nunca incluye r_t. En t = 0, el rating previo y su indicador valen 0.
- **Transformer:** `nn.TransformerEncoder` con 3 capas, 4 cabezas, feed-forward de 4·d, GELU y pre-normalización (`norm_first=True`). **Dropout = 0** (valor por defecto de `entrenar.py`; la clase admite 0,1). Se eligió por costo: en CPU cada capa de dropout tardaba ≈ 0,1 s por lote, casi el triple del paso completo. La regularización queda a cargo del weight decay y de la selección del checkpoint por cross-entropy de validación. Los `config.json` de las corridas en Colab confirman `dropout: 0.0`.
- **Máscara causal (3T × 3T):** es triangular superior. Cada token ve solo a los anteriores.
- **Alineación:** las logits de a_t se leen de la salida de los tokens s_t (posiciones 1, 4, 7, …), que vieron R̂_≤t, s_≤t y a_<t, pero no a_t.
- **Salida:** las logits son h_s · Eᵀ + b, con **pesos compartidos** con la tabla de embeddings de ítems (sin el relleno) y un sesgo por ítem.
- **Ítems ya mostrados:** `seen_before_mask` pone −∞ en las logits de los ítems a_<t, al entrenar y al recomendar.
- **Padding:** no hay. Los episodios de train tienen siempre T = 20. Al recomendar en el paso t, la secuencia tiene largo t + 1 y la máscara causal la vuelve equivalente a un prefijo.
- **Pérdida:** cross-entropy del ítem registrado en los 20 pasos (`dt_loss`).
- **No fuga:** un test altera a_t, R̂ y el estado de los pasos ≥ t y verifica que las logits del paso t no cambian. Pasa junto con el resto de los tests (ver `reproducibilidad.md`).
- **Grupo oculto:** el token "desconocido" existe en el embedding de grupos. En cada lote de train, el **30 %** de los episodios se entrena con el grupo reemplazado por "desconocido" (*group dropout*, `group_dropout = 0,3`), elegidos al azar en cada época. Así el mismo modelo sirve con grupo visible y oculto. IQL usa el mismo mecanismo y la misma fracción.

### 3.2 Entrenamiento

- AdamW con lr máximo 1e-3 y weight decay 0,1, scheduler `OneCycleLR` con sus valores por defecto (el lr sube durante el primer 30 % de los pasos y luego baja con forma coseno) y recorte de la norma del gradiente en 1,0.
- Lotes de 256 episodios: 10 épocas de 289 pasos cada una (⌈73.827 / 256⌉).
- Checkpoint con la menor cross-entropy de validación.

Con logs `random`, la cross-entropy de validación queda apenas por debajo de la de una predicción uniforme sobre el catálogo, log(752) ≈ 6,62. Es lo esperable con logs uniformes. El ítem registrado es casi impredecible, y lo que el modelo puede aprender es la relación débil entre el ítem y el retorno que siguió. Desde la mitad del entrenamiento la cross-entropy de train sigue bajando y la de validación no: el modelo empieza a memorizar episodios, y el checkpoint se elige por validación. Con logs `mixto`, en cambio, la cross-entropy baja claramente: el ítem registrado es más predecible porque lo eligió un sistema que conocía el grupo. En los dos casos la pérdida mide imitación de los logs, no calidad de recomendación (Figura 2 de `resultados.md`).


### 3.3 Política

`DTPolicy` arma en cada paso t una secuencia de largo t + 1:
- R̂_k = objetivo − suma de los ratings revelados antes de k, incluidos los del warm-up (el objetivo se refiere a la sesión completa de 20 pasos);
- los ítems ya mostrados, más un relleno en la posición t;
- los ratings previos como estado;
- el grupo, o "desconocido" si está oculto.

Las logits del paso t son los puntajes que recibe el protocolo. Si la sesión supera el horizonte del modelo, la política lanza un error.

---

## 4. IQL

### 4.1 Diseño

Implementación en `modelos/iql.py`.

**Codificador del historial (`HistoryEncoder`, d = 128):**
- Cada par previo (ítem, rating) se representa como embedding del ítem + capa lineal del rating centrado como (r − 3)/2.
- La secuencia arranca con un vector de inicio aprendido, que representa el historial vacío. A todas las posiciones se les suma el embedding del grupo (o "desconocido").
- Una **GRU** recorre la secuencia. A su salida se le suman otra vez el grupo y un embedding del paso, y pasa por LayerNorm → lineal → GELU.
- Con k pares, devuelve **k + 1 estados** h_0 … h_k, donde h_t resume los pasos < t. Es causal por construcción, y h_{t+1} se usa como s' en el objetivo de Q.

**Tres redes independientes.** Q, V y π tienen **cada una su propio codificador** y una cabeza MLP (lineal → GELU → lineal):
- Q y π dan una salida por ítem (n_items);
- V da una salida escalar.

Así, cada pérdida entrena solo su red, incluido su codificador. La red objetivo Q̄ es una copia de Q sin gradiente.

Las tres pérdidas, con u = Q̄(s, a) − V(s):

```
L_V = E[ |τ − 1(u < 0)| · u² ]
L_Q = E[ (r + γ · (1 − terminal) · V(s') − Q(s, a))² ]
L_π = E[ min(exp(β · (Q̄(s, a) − V(s))), w_max) · (−log π(a | s)) ]
```

- **Recompensa:** está centrada y escalada como r' = (r − 3)/2, en el rango [−1, 1]. No cambia qué acción es mejor, pero fija la escala de las ventajas y, con ella, el efecto de β.
- **Último paso:** es terminal (`not_done[-1] = 0`), con objetivo TD = r', sin bootstrapping.
- **Red objetivo:** Q̄ se actualiza con promedio de Polyak (`lerp_`), Q̄ ← (1 − λ)·Q̄ + λ·Q con λ = 0,005, **después de cada paso de optimización**. Q̄ se usa para el objetivo de V y para las ventajas de AWR.
- **Optimización:** tres Adam independientes (uno por red: V, Q y π), lr 3e-4, sin weight decay, lotes de 256 episodios, recorte de la norma del gradiente en 1,0 **por red** y 10 épocas. Se guarda el último checkpoint: las pérdidas no miden calidad, y la configuración se elige con el protocolo en validación.
- **Gradientes separados:**
  - Q̄(s, a) y los pesos de AWR se calculan bajo `no_grad`;
  - V(s') entra en L_Q con `detach()`;
  - como las redes no comparten parámetros, L_V solo mueve a V, L_Q solo a Q y L_π solo a π.
- **Pesos de AWR:** min(exp(β·u), w_max), con w_max = 100 (`max_weight` de `entrenar.py`, igual en todas las corridas).
- **Diagnósticos registrados:** NLL de behavior cloning, media y desvío de la ventaja, peso medio, fracción truncada, V medio y Q medio.
- **Ítems ya mostrados:** se enmascaran en las logits de π al entrenar. Al recomendar, el protocolo los descarta tanto para π como para el máximo de Q.
- **Dos políticas (`IQLPolicy`):** `mode="pi"` ordena por las logits de π en el estado actual h_t, y `mode="q"` ordena por Q(s_t, ·) sobre todo el catálogo disponible.

**Diferencia de diseño con el DT.** IQL resume el historial completo de pares (ítem, rating) en un estado recurrente, con el grupo sumado en todas las posiciones. El DT, en cambio, ve el grupo solo en los tokens s_t y los ítems previos en los tokens a.

### 4.2 Barrido en validación (semilla 0)

Se barrieron γ ∈ {0; 0,9} × τ ∈ {0,7; 0,9} × β ∈ {3; 10}, evaluando π y el máximo de Q con el promedio del normalizado en las cuatro condiciones (Tabla 4 de `resultados.md`).

- **Configuración elegida:** γ = 0, τ = 0,7, β = 10, la mejor en π. Para comparar γ se mantuvo también la mejor con γ = 0,9 (τ = 0,7, β = 10).
- **τ y β casi no influyen:** las diferencias entre configuraciones son del orden de la dispersión entre semillas. Con β = 3, π es casi behavior cloning; con β = 10 es más selectiva sin quedar dominada por el truncado de los pesos. Con γ = 0, el máximo de Q no depende de τ ni de β, porque el objetivo de Q es solo r y Q no recibe gradientes de V ni de π; con γ = 0,9 depende de τ, a través de V(s'), pero no de β. La Tabla 4 lo confirma.
- **Las pérdidas no sirvieron para elegir:** L_π sube durante el entrenamiento porque los pesos de AWR se concentran, no porque π empeore.
- **Error detectado y corregido.** En la primera corrida (24/11/2026), el recorte de gradientes se aplicaba sobre los parámetros de V, Q y π juntos. Con β = 10, el gradiente grande de π achicaba también el de Q, y Q dependía de β, algo que la teoría descarta. Lo revelaron justamente las filas con γ = 0 de la Tabla 4. Se agregó un test que lo verifica, se recorta cada red por separado y se volvieron a entrenar y evaluar todos los modelos (detalle en `reproducibilidad.md`). El DT y las líneas base dieron exactamente lo mismo; en IQL los cambios son chicos, salvo con grupo oculto: con γ = 0, el máximo de Q mejoró con logs `random` y empeoró con `mixto` (Tablas 1 y 3).
- **Curvas (Figura 3 de `resultados.md`):** con γ = 0 todo se estabiliza, y Q medio coincide con la recompensa media de los logs. Con γ = 0,9, Q y V siguen creciendo al final de las 10 épocas: el bootstrapping no convergió. Los resultados con γ = 0,9, en especial los del máximo de Q, salen de una Q a medio entrenar. Esto no dependía del recorte de gradientes: las curvas son las mismas antes y después del arreglo.

---

## 5. Resultados principales (test)

Los resultados con logs `random` están en las Tablas 1 (normalizado), 1b (hit rate y NDCG@10) y 1c (por grupo) de `resultados.md`, junto con su lectura detallada. Las conclusiones se apoyan en el normalizado. Las métricas secundarias coinciden en los extremos, pero cambian el orden en el medio: el hit rate trata igual un 4 que un 5 y un 1 que un 3, y el NDCG@10 mide solo el primer ranking. Por ejemplo, IQL π obtiene más retorno que `item_mean` con menos ítems ≥ 4, y su primer ranking es el peor de los modelos, porque ordena por imitación reponderada y no por rating esperado.

- **Ningún modelo supera a la mejor línea base.** `group_posterior` domina las cuatro condiciones. Con logs uniformes, el rating medio por grupo e ítem es un estimador insesgado y casi exacto, y esa línea base lo usa directamente.
- **El DT no personaliza con logs aleatorios.** Empata con `item_mean`, con grupo visible y oculto, y la reproduce grupo por grupo. La acción registrada no depende del grupo, y la única señal que liga ítem, grupo y retorno (los ítems buenos para un grupo aparecen más en sus episodios de retorno alto) es débil. El DT aprende un ranking global.
- **IQL personaliza, sobre todo el máximo de Q,** que es el mejor modelo en las cuatro condiciones. Con γ = 0, Q(s, a) es una regresión del rating esperado dado el estado, y su máximo equivale a un `group_mean` aprendido. Supera a π porque, con logs uniformes, todas las acciones están bien cubiertas en todos los estados y el riesgo de extrapolación casi no aparece. π queda atada a la distribución de comportamiento por la pérdida de AWR.
- **`popularity` queda por debajo del azar.** Con logs uniformes, la frecuencia no tiene información: la línea base recomienda siempre la misma lista arbitraria, y su resultado es varianza, no una señal aprendida.
- **Con grupo oculto, ningún modelo supera a `item_mean` ni se acerca a `group_posterior`,** tampoco con warm-up 5. No aprendieron a inferir el grupo a partir de los ratings de la sesión. Por grupo (Tabla 1c), IQL π y el máximo de Q se inclinan hacia el grupo 4. **Hipótesis (sin verificar):**
  1. Las recompensas no se normalizan por grupo. En los estados sin grupo, V promedia sobre todos los grupos, así que las transiciones del grupo 4, que pone ratings altos, tienen ventajas positivas casi siempre, y exp(β·u) con β = 10 las amplifica. π "desconocido" termina imitando lo que le gusta al grupo 4.
  2. El group dropout (sección 3.1) puede ser insuficiente: el modelo puede tratar "desconocido" como un noveno grupo en lugar de inferirlo.

  Pruebas posibles, en validación: normalizar la recompensa por grupo, o reentrenar con más group dropout (por ejemplo 0,6), y comparar la condición de grupo oculto por grupo.
- **γ = 0 frente a γ = 0,9.** γ = 0,9 no mejora en ninguna condición: con π empata con grupo visible y es peor con grupo oculto, y con el máximo de Q es peor en las cuatro condiciones. En este generador un ítem no cambia los ratings futuros: el único valor secuencial es la información sobre el grupo, y ninguna variante la explota. γ > 0 solo agrega bootstrapping y su error, con una Q que además no convergió.
- **π frente al máximo de Q.** Con logs uniformes, el máximo de Q es mejor o igual a π en todas las condiciones. La ventaja de π aparece recién con logs sesgados (sección 7).

---

## 6. Return conditioning (DT, logs `random`)

**Diseño.** Se pidieron nueve retornos: los percentiles 10, 25, 50, 75, 90 y 99 de los retornos de los episodios de train (46 a 89), el máximo de train (97) y dos valores fuera del soporte (107 y 117). En validación ganó R̂ = 117, en empate práctico con 107 y 97. En test se evaluó el barrido completo con las 3 semillas, en las cuatro condiciones; con warm-up se compara `full_return` (los 20 pasos), porque el objetivo se refiere a la sesión completa. Los resultados están en las Tablas 2 y 2b y en la Figura 1 de `resultados.md`.

- **El condicionamiento funciona dentro del soporte y en ambas direcciones.** Hasta unos 80, el retorno obtenido sigue la diagonal; si se pide 46, el modelo elige deliberadamente ítems malos y queda por debajo del azar. El DT sí aprendió qué ítems llevan a retornos bajos o altos, aunque no lo use para personalizar por grupo.
- **Se satura arriba y no extrapola.** Desde unos 89 el retorno obtenido se estanca, y pedir 107 o 117, fuera del soporte, no cambia nada. Elegir 117 en validación equivale, en la práctica, a "pedir el máximo".
- **Incertidumbre.** El desvío entre semillas y el IC por usuario son chicos frente a las diferencias entre retornos pedidos. El IC es más angosto en el centro del soporte: el DT funciona como un controlador, porque R̂_t se descuenta con cada rating revelado y el modelo compensa en los pasos siguientes. En los extremos ya no puede compensar.
- **Por grupo, el soporte relevante es el de cada grupo.** Cada grupo tiene su propio techo, que sigue su generosidad (sección 1.2), y algunos tienen piso: el grupo 4 casi no tiene ítems que puntúe bajo. El grupo 7 se aparta de la diagonal ya en 81: para él, pedir 81 es extrapolación aunque esté dentro del soporte global. En normalizado, el techo de cada grupo queda por debajo de `group_mean`: pedir más retorno no alcanza para personalizar.
- **Límites.** Con warm-up 5 el techo baja, porque 5 de los 20 ítems salen al azar. Con grupo oculto, al modelo le cuesta bajar el retorno: sin el grupo no sabe qué ítems son malos para ese usuario. Con logs `mixto` (solo en validación), ese efecto del grupo es mucho más fuerte: con grupo visible el DT imita las sesiones malas del sistema anterior para ese grupo, y sin el grupo no puede apuntar a los ítems malos del usuario.

---

## 7. Calidad de los logs

**Setup.** DT e IQL se reentrenaron con los logs `mixto` (3 semillas). IQL usa los hiperparámetros elegidos con logs `random`. El retorno pedido al DT se volvió a elegir en validación (R̂ = 99, el máximo de train con estos logs). Las líneas base se ajustaron con los mismos logs, y se agregó el sistema anterior con ε = 0. Los resultados y su lectura detallada por condición están en la Tabla 3 de `resultados.md`.

- **Las líneas base cambian por sesgo de selección.**
  - `popularity` pasa de rendir peor que el azar a superar a `item_mean`, porque lo que más se mostró es lo que el sistema anterior consideraba bueno.
  - `item_mean` empeora: cada ítem se mostró sobre todo a los grupos que lo valoran bien. El sesgo es mayor en los ítems de nicho, así que cambia el orden de los ítems y no solo el nivel de las medias.
  - `group_mean` casi no cambia, porque condicionar por grupo elimina el sesgo.
- **Entre datasets** (valores de referencia del protocolo; no se corrió Goodreads). `item_mean` rinde mucho mejor en Netflix que en Goodreads. Un ranking global sirve si los grupos coinciden en qué ítems son buenos, y en Netflix las correlaciones de gustos entre grupos son siempre positivas (sección 1.2). Con logs uniformes, `popularity` es una lista fija arbitraria en los dos datasets, y su signo depende del azar de cada catálogo.
- **El DT ahora personaliza.** Las sesiones de retorno alto son las del sistema anterior explotando según el grupo, así que imitarlas significa elegir lo bueno para ese grupo.
- **Con grupo visible, IQL π es el mejor modelo y empata con `group_mean`,** con γ = 0 y con γ = 0,9. AWR parte de una política de comportamiento que ya es buena y la mejora reponderando por ventaja.
- **Todos los modelos superan al sistema que generó los datos, igual que las líneas base.** Hay dos razones:
  1. Eligen de forma determinística el ítem de mayor puntaje, mientras que el sistema anterior muestrea con softmax(μ/τ).
  2. `mixto` mezcla sesiones de distinta calidad, incluidas aleatorias, que los métodos offline pueden recombinar.
- **El máximo de Q con γ = 0,9 colapsa con grupo oculto.** Con logs sesgados, la cobertura por estado es despareja. Sin el grupo, Q sobreestima ítems poco cubiertos, el máximo los elige y el bootstrapping propaga el error. π con el mismo γ, que se entrena solo con acciones registradas, no sufre este problema. Es el **error de extrapolación** que IQL evita al entrenar y que el máximo de Q reintroduce al recomendar.

---

## 8. Comparación DT vs. IQL

| | DT | IQL |
|---|---|---|
| Mecanismo | imita trayectorias condicionado por el retorno | estima valores y extrae una π con ventaja positiva dentro del soporte |
| Qué necesita de los logs | que las trayectorias de retorno alto difieran por sus acciones | cobertura de acciones por estado |
| Resultado observado | con logs `random` no personaliza (≈ `item_mean`); con `mixto` personaliza | personaliza con ambos logs; su mejor variante depende de la cobertura (máx. Q con `random`, π con `mixto`) |

Con logs uniformes, IQL aprovecha mejor la información. Q aprende el rating esperado por estado y acción con todas las acciones cubiertas. En cambio, el DT solo puede explotar la correlación débil entre ítem y retorno, sin una atribución por acción.

Con logs de un sistema que ya personaliza, la diferencia se vuelve chica (Tabla 3 de `resultados.md`). Las trayectorias de retorno alto ya contienen la decisión correcta, y el DT tiene algo concreto que imitar.

En las dos situaciones, el DT da un control explícito del retorno que ninguna variante de IQL ofrece, aunque saturado arriba. A su vez, π de IQL es la única opción robusta cuando la cobertura es despareja.

---

## 9. Conclusiones y límites

- Con logs uniformes, ninguno de los dos métodos supera a las líneas base por grupo. IQL personaliza más que el DT.
- El DT sigue al retorno pedido dentro del soporte y se satura arriba. Cada grupo tiene su propio techo y algunos tienen piso, así que el soporte relevante es el de cada grupo, no el global.
- Con logs de un sistema anterior, ambos superan con amplitud a ese sistema y quedan a la par de `group_mean`.
- Ninguno aprendió a inferir el grupo durante la sesión como lo hace `group_posterior`. Este es el principal margen de mejora.

**Límites.**
- **Datos y simulador:** los datos son sintéticos y el rating depende solo del grupo y del ítem, sin efectos de orden. Por eso hay poco valor secuencial y γ > 0 no puede aportar. Además, el simulador usa usuarios de test con ratings completos y no modela abandono, así que los resultados miden retorno simulado y no comportamiento real.
- **Selección e incertidumbre:**
  - La selección en validación es aproximada, porque su catálogo difiere del de test.
  - Los hiperparámetros de IQL para `mixto` se tomaron del barrido con `random`.
  - Con 3 semillas y 200 usuarios por grupo, las diferencias chicas por grupo no son concluyentes.
- **Pendiente de verificar:**
  - con γ = 0,9, la Q no convergió en 10 épocas;
  - las hipótesis sobre el grupo oculto no se pusieron a prueba;
  - solo se evaluó Netflix.

---

## 10. Uso de IA

[COMPLETAR por el grupo; el detalle va en la bitácora.] Indicar qué partes se hicieron con asistencia de IA (por ejemplo, la implementación inicial de `modelos/`, el evaluador por lotes o la redacción del reporte) y, sobre todo, qué se verificó:
- los tests de no fuga y de alineación;
- la equivalencia del evaluador por lotes con el protocolo;
- la coincidencia de las líneas base con los valores de referencia del protocolo;
- la revisión de cada cifra del reporte contra los CSV de resultados;
- las decisiones de modelado que el grupo revisó y puede justificar.

