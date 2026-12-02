# Recomendación con RL offline sobre logs de Netflix: Decision Transformer e Implicit Q-Learning frente a líneas base simples

## RESUMEN

Este trabajo evalúa si un Decision Transformer (DT) y un Implicit Q-Learning (IQL), entrenados con logs de Netflix (3 semillas por modelo), pueden construir un recomendador competitivo frente a baselines simples. La evaluación usa sesiones simuladas de 20 pasos en cuatro condiciones (grupo visible u oculto, warm-up 0 o 5). Con los logs originales (aleatorios), ningún modelo supera a `group_mean` ni a `group_posterior`: el DT empata con `item_mean` y no personaliza, mientras que IQL sí lo hace, con su mejor variante en el máximo de Q con $\gamma = 0$. Además, el DT sigue el retorno pedido hasta unos 80 y luego se satura. Con logs `mixto`, ambos superan ampliamente al sistema generador de los datos, y IQL π queda empatado con `group_mean`. En cambio, el máximo de Q con $\gamma = 0{,}9$ colapsa con grupo oculto, síntoma de error de extrapolación.

## I. INTRODUCCIÓN

Los sistemas de recomendación suelen entrenarse para predecir la próxima interacción de forma aislada, pero una sesión es una secuencia: lo que se muestra ahora condiciona lo que el usuario hará y valorará después. Este trabajo estudia si dos algoritmos de aprendizaje por refuerzo (RL) offline, Decision Transformer (DT) e Implicit Q-Learning (IQL), pueden aprender a recomendar únicamente a partir de logs históricos de Netflix, sin interactuar con usuarios reales. El objetivo es compararlos con baselines simples (`item_mean`, `group_mean`, `group_posterior`, `popularity`) mediante sesiones simuladas de 20 pasos, bajo distintas condiciones: grupo de usuario visible u oculto, warm-up de 0 o 5 pasos, y logs originales (aleatorios) o `mixto`.

Recomendar puede formularse como un proceso de decisión de Markov: el estado es el historial de la sesión, la acción es el ítem mostrado y la recompensa es la valoración del usuario (Shani et al., 2005). Esta formulación permite optimizar el retorno acumulado en lugar de la respuesta inmediata, y es la base de la literatura de recomendación con RL (Afsar et al., 2022). El problema práctico es que probar políticas en producción es costoso y riesgoso, por lo que se recurre a datos registrados, como en Chen et al. (2019) para YouTube. Esto es RL offline (Levine et al., 2020), donde el desafío central es el error de extrapolación: los métodos basados en valores sobreestiman acciones poco presentes en los datos y el bootstrapping propaga ese error (Fujimoto et al., 2019).

Los dos algoritmos abordan esta dificultad de maneras distintas. IQL (Kostrikov et al., 2022) estima $V$ mediante regresión de expectil usando solo acciones registradas, entrena $Q$ por diferencias temporales con ese $V$ y extrae la política con regresión ponderada por ventaja (Peng et al., 2019), de modo que nunca evalúa acciones fuera del soporte de los datos. El DT (Chen et al., 2021) replantea el RL como modelado de secuencias: un transformer causal predice la acción condicionado al retorno deseado, el historial y el estado, y no requiere bootstrapping ni funciones de valor. Ambos se ajustan a la recomendación porque el historial de la sesión funciona como estado y los logs ya contienen trayectorias (ítem, valoración). Además, el DT permite controlar el nivel de retorno pedido, y IQL permite comparar el uso de $\gamma = 0$ (valoración inmediata) con $\gamma > 0$ (valor secuencial).

## II. MARCO TEÓRICO

### Dataset

Se utilizó el conjunto de datos sintéticos de Netflix con 8 grupos. El conjunto de train contiene 16.000 usuarios (2.000 por grupo) y 752 películas. Cada usuario tiene entre 25 y 200 ítems valorados (ratings enteros de 1 a 5), en el orden registrado, y los logs originales provienen de una política de registro uniforme. La partición por usuario (`split_by_user`, estratificada por grupo, semilla 0) separa 90 % para ajuste y 10 % para validación (14.400 y 1.600 usuarios). Cada usuario se transformó a formato largo, con una fila por interacción: 1.615.959 entradas en train.

El conjunto de test tiene 1.600 usuarios nuevos (200 por grupo), con rating para los 752 ítems. Sus identificadores no guardan relación con los de train ni val, y su orden es el del catálogo, no un orden de consumo, por lo que predecir "el siguiente ID" no mide nada. Test se usó una única vez, para la tabla final. Los parámetros $\mu$ y $\sigma$ de cada grupo e ítem (`groups/*.csv`) se usaron solo para análisis, nunca dentro de una política.

La exploración de los datos arrojó los siguientes hechos, que se usan en el resto del trabajo:

- **La política de registro no informa sobre la calidad.** El rating medio es constante a lo largo de la trayectoria y la correlación entre la frecuencia de un ítem y su rating medio es −0,04.
- **Los grupos difieren en escala.** El rating medio va de 2,12 (grupo 7) a 4,16 (grupo 4), con orden de generosidad 4 > 0 > 1 ≈ 6 > 2 > 5 ≈ 3 > 7.
- **Los grupos difieren en gustos.** La correlación entre los ratings medios por ítem de cada par de grupos es siempre positiva pero moderada (0,33 a 0,81). Hay dos bloques de grupos parecidos, {0, 1, 3} y {0, 2, 4, 6}, con el grupo 0 como puente; los grupos 5 y 7 son los más distintos.

De ello se desprenden dos propiedades centrales: dos usuarios del mismo grupo tienen los mismos gustos esperados, y el rating de un ítem no depende de qué otros ítems vio antes el usuario. Por lo tanto, con logs uniformes las acciones registradas no dependen del grupo, y el único valor secuencial posible es la información que se gana sobre el grupo. Conocer el grupo equivale a saber casi todo lo que puede saberse del usuario, y el retorno crudo depende tanto de él que se justifica una métrica normalizada.

### Planteo del problema como MDP

Un MDP (*Markov Decision Process*) modela la toma de decisiones secuencial mediante estados, acciones, recompensas y transiciones, y orienta el aprendizaje de políticas que maximicen la recompensa a largo plazo. Aquí, cada episodio es una sesión de 20 recomendaciones a un usuario, y el retorno es la suma de los ratings obtenidos. La política $\pi$ decide qué ítem mostrar según lo observado hasta el momento. El problema se aborda en RL offline: se aprende solo de registros generados por una política de comportamiento, sin probar recomendaciones nuevas.

| Elemento | Definición |
|---|---|
| Estado $s_t$ | grupo (o "desconocido"), ítems mostrados y ratings revelados hasta $t-1$, paso $t$ |
| Acción $a_t$ | ítem del catálogo todavía no mostrado en la sesión |
| Recompensa $r_t$ | rating de $a_t$, revelado después de mostrarlo |
| Transición | se agrega $(a_t, r_t)$ al historial |
| Horizonte | 20 pasos; el último es terminal |
| Descuento $\gamma$ | DT: no usa $\gamma$. IQL: $\gamma \in \{0;\,0{,}9\}$. El retorno evaluado es la suma sin descontar |

El estado no es el usuario, que no se observa, sino lo que la política sabe de él en ese momento. Las trayectorias de cada usuario se cortan en episodios de 20 pasos consecutivos (`make_episodes`), descartando los ítems sobrantes. El retorno pendiente $\hat R_t = r_t + \dots + r_{19}$ se calcula dentro del episodio, de modo que su escala (20–100) coincide con la de una sesión evaluada. El retorno medio de un episodio de train es 64,3 con logs `random` y 74,6 con `mixto`.

### Protocolo de evaluación

Se usó sin cambios el protocolo común de simulación (`protocolo/`). En cada uno de los 20 pasos la política devuelve un puntaje por ítem; el protocolo descarta lo ya mostrado, elige el de mayor puntaje (desempate al azar con semilla fija) y recién entonces revela su rating. La política nunca accede a los ratings ocultos.

| Condición | Qué sabe la política al empezar | Qué mide |
|---|---|---|
| Grupo visible, warm-up 0 | el grupo | personalización por segmento |
| Grupo oculto, warm-up 0 | nada (cold-start estricto) | adaptación solo con el feedback de la sesión |
| Warm-up 5 (visible u oculto) | 5 ítems al azar con sus ratings | uso de un historial inicial; no es cold-start |

Con warm-up, las métricas cuentan solo los 15 pasos que decide la política. La métrica principal es el retorno normalizado (0 para el azar, 1 para el oráculo); las secundarias son el hit rate (fracción de ratings $\geq 4$) y el NDCG@10 del primer paso. Cada usuario se evalúa con 3 semillas de sesión y el IC 95 % se calcula con $n$ = usuarios; aparte se reporta la dispersión entre 3 semillas de entrenamiento, por separado. La validación sirvió para elegir el retorno pedido al DT y $\tau$, $\beta$ y $\gamma$ de IQL; su catálogo se restringe a los ítems de cada usuario, por lo que sus números no son comparables con los de test. Se evaluó además la robustez frente a logs sesgados de un sistema anterior (`mixto`).

| Línea base | Qué hace | Por qué se incluye |
|---|---|---|
| `random` | elige al azar; es la política de registro | define el 0 del normalizado |
| `popularity` | ordena por frecuencia en los logs | mide si alcanza con imitar lo que más se mostró |
| `item_mean` | ordena por rating medio del ítem | el mejor ranking igual para todos |
| `group_mean` | rating medio en el grupo, si es visible | personalización por segmento |
| `group_posterior` | infiere el grupo con los ratings observados | adaptación explícita durante la sesión |
| `sistema_anterior_eps0` | solo con logs `mixto`: el sistema que generó los logs, sin exploración | referencia de la política de registro |

### Decision Transformer (DT)

El DT (Chen et al., 2021) reformula el RL offline como modelado de secuencias supervisado, sin funciones de valor, bootstrapping ni maximización sobre acciones. Cada episodio se modela como una secuencia causal de tripletas $(\hat R_t, s_t, a_t)$ (retorno restante, estado y acción), y el modelo predice $a_t$ desde la salida del token $s_t$, sin acceso a $a_t$ ni a $r_t$. Al condicionarlo con un retorno objetivo elevado, imita los patrones de las trayectorias más exitosas de los datos, sin exploración en línea. La implementación de este trabajo no garantiza obtener ese comportamiento.

### Implicit Q-Learning (IQL)

IQL (Kostrikov et al., 2022) resuelve el error de extrapolación. Q-learning clásico usa el máximo sobre todas las acciones en el objetivo de Bellman; en offline ese máximo incluye acciones casi ausentes de los datos, cuyo $Q$ está mal estimado, y como no pueden probarse, un error optimista se elige y el bootstrapping lo propaga. IQL evalúa $Q$ solo en acciones registradas y reemplaza el máximo por una regresión de expectil:

$$L_V = \mathbb{E}\left[\,|\tau - \mathbb{1}(u<0)|\,u^2\right],\quad u = \bar Q(s,a) - V(s)$$

Con $\tau > 0{,}5$, quedarse por debajo cuesta más que pasarse, y $V(s)$ se acerca al mejor valor visto en los datos (al máximo cuando $\tau \to 1$). Luego $Q$ se entrena por diferencias temporales con ese $V$:

$$L_Q = \mathbb{E}\left[\left(r + \gamma(1-\text{terminal})\,V(s') - Q(s,a)\right)^2\right]$$

Como $Q$ y $V$ no son una política, esta se extrae con regresión ponderada por ventaja (AWR; Peng et al., 2019): un behavior cloning donde cada ejemplo se pondera por la ventaja,

$$L_\pi = \mathbb{E}\left[\min\!\left(e^{\beta(\bar Q(s,a)-V(s))},\,w_{\max}\right)\cdot\left(-\log\pi(a\mid s)\right)\right]$$

Con $\beta \approx 0$ equivale a behavior cloning puro; con $\beta$ grande el peso se concentra en las acciones de mayor ventaja. Como $\pi$ solo se entrena con acciones del dataset, permanece dentro del soporte de los datos, diferencia clave frente a tomar el máximo de $Q$. Una red objetivo $\bar Q$, actualizada con promedio de Polyak, estabiliza el entrenamiento, y cada pérdida actualiza solo su propia red.

## III. METODOLOGÍA

### Decision Transformer

La implementación (`modelos/dt.py`) es un DT clásico con tokens intercalados de dimensión $d_{model} = 128$:

| Token | Representación |
|---|---|
| $\hat R_t$ | $\hat R_t/100$ → capa lineal (1 → d) |
| $s_t$ | embedding del grupo (9 entradas: 8 grupos + "desconocido") + capa lineal sobre [rating previo centrado $(r-3)/2$, indicador de rating previo] |
| $a_t$ | embedding del ítem ($n_{items}+1$ entradas; la última es el relleno del $a_t$ aún inexistente) |

A cada token se le suma un embedding del paso $t$ y uno del tipo de token, seguido de LayerNorm. El estado es mínimo (grupo y último rating revelado), porque el resto del historial lo ve el transformer en los tokens $a_{<t}$; $s_t$ nunca incluye $r_t$, y en $t=0$ el rating previo y su indicador valen 0. El transformer (`nn.TransformerEncoder`) tiene 3 capas, 4 cabezas, feed-forward de $4d$, GELU y pre-normalización. El dropout es 0, por costo (en CPU cada capa de dropout tardaba ≈ 0,1 s por lote, casi el triple del paso completo); la regularización queda a cargo del weight decay y de la selección del checkpoint por cross-entropy de validación.

La máscara causal ($3T \times 3T$) es triangular superior. Las logits de $a_t$ se leen de la salida de los tokens $s_t$, que vieron $\hat R_{\leq t}$, $s_{\leq t}$ y $a_{<t}$ pero no $a_t$. Las logits son $h_s E^\top + b$, con pesos compartidos con la tabla de embeddings de ítems y un sesgo por ítem, y se enmascaran con $-\infty$ los ítems ya mostrados, tanto al entrenar como al recomendar. Los episodios de train tienen siempre $T=20$, por lo que no hay padding. La pérdida es la cross-entropy del ítem registrado en los 20 pasos. Un test altera $a_t$, $\hat R$ y el estado de los pasos $\geq t$ y verifica que las logits del paso $t$ no cambian (no fuga).

Para el grupo oculto, el 30 % de los episodios de cada lote se entrena con el grupo reemplazado por "desconocido" (*group dropout*, elegidos al azar en cada época), de modo que el mismo modelo sirve con grupo visible y oculto. IQL usa el mismo mecanismo y fracción.

El entrenamiento usa AdamW (lr máximo 1e-3, weight decay 0,1), `OneCycleLR` con valores por defecto (sube durante el primer 30 % de los pasos y luego baja con forma coseno) y recorte de gradiente en 1,0. Los lotes son de 256 episodios, con 10 épocas de 289 pasos (⌈73.827/256⌉), y se conserva el checkpoint de menor cross-entropy de validación.

`DTPolicy` arma en cada paso $t$ una secuencia de largo $t+1$ con: $\hat R_k$ = objetivo menos la suma de los ratings revelados antes de $k$ (incluidos los del warm-up, ya que el objetivo se refiere a la sesión de 20 pasos); los ítems ya mostrados más un relleno en la posición $t$; los ratings previos como estado; y el grupo o "desconocido". Las logits del paso $t$ son los puntajes que recibe el protocolo.

### IQL

La implementación (`modelos/iql.py`) usa un codificador del historial (`HistoryEncoder`, $d=128$). Cada par previo (ítem, rating) se representa como embedding del ítem más una capa lineal del rating centrado $(r-3)/2$; la secuencia arranca con un vector de inicio aprendido (historial vacío) y el embedding del grupo se suma a todas las posiciones. Una GRU recorre la secuencia y a su salida se le suman nuevamente el grupo y un embedding del paso, seguido de LayerNorm → lineal → GELU. Con $k$ pares devuelve $k+1$ estados $h_0 \dots h_k$, donde $h_t$ resume los pasos previos a $t$; es causal por construcción, y $h_{t+1}$ se usa como $s'$ en el objetivo de $Q$. A diferencia del DT, que ve el grupo solo en los tokens $s_t$, IQL resume todo el historial en un estado recurrente.

$Q$, $V$ y $\pi$ son tres redes independientes, cada una con su propio codificador y una cabeza MLP (lineal → GELU → lineal): $Q$ y $\pi$ dan una salida por ítem, $V$ una escalar. La red objetivo $\bar Q$ es una copia sin gradiente de $Q$, actualizada tras cada paso de optimización con $\bar Q \leftarrow (1-\lambda)\bar Q + \lambda Q$, $\lambda = 0{,}005$; se usa para el objetivo de $V$ y para las ventajas de AWR. Las recompensas se centran y escalan como $r' = (r-3)/2 \in [-1,1]$, lo que no cambia qué acción es mejor pero fija la escala de las ventajas y, con ella, el efecto de $\beta$. El último paso es terminal, con objetivo TD $= r'$. Los pesos de AWR se truncan en $w_{\max} = 100$.

Los gradientes están separados: $\bar Q(s,a)$ y los pesos de AWR se calculan bajo `no_grad`, $V(s')$ entra en $L_Q$ con `detach()`, y como las redes no comparten parámetros, $L_V$ solo mueve a $V$, $L_Q$ a $Q$ y $L_\pi$ a $\pi$. Se usan tres Adam independientes (lr 3e-4, sin weight decay), lotes de 256 episodios, recorte de gradiente en 1,0 y 10 épocas. Se guarda el último checkpoint, porque las pérdidas no miden calidad y la configuración se elige con el protocolo en validación. Los ítems ya mostrados se enmascaran en las logits de $\pi$ al entrenar. `IQLPolicy` ofrece dos modos: `mode="pi"` ordena por las logits de $\pi$ en $h_t$, y `mode="q"` ordena por $Q(s_t,\cdot)$ sobre el catálogo disponible.

**Barrido en validación (semilla 0).** Se barrieron $\gamma \in \{0;\,0{,}9\}$, $\tau \in \{0{,}7;\,0{,}9\}$ y $\beta \in \{3;\,10\}$, evaluando $\pi$ y el máximo de $Q$ con el promedio del normalizado en las cuatro condiciones. Se eligió $\gamma=0$, $\tau=0{,}7$, $\beta=10$, la mejor en $\pi$; para comparar $\gamma$ se mantuvo también la mejor con $\gamma=0{,}9$ ($\tau=0{,}7$, $\beta=10$). $\tau$ y $\beta$ casi no influyen: las diferencias son menores que la dispersión entre semillas. Con $\beta=3$, $\pi$ es casi behavior cloning; con $\beta=10$ es más selectiva sin quedar dominada por el truncado. Con $\gamma=0$, el máximo de $Q$ no depende de $\tau$ ni $\beta$, así que las diferencias entre esas filas miden ruido entre corridas teóricamente iguales (probablemente operaciones no deterministas de la GPU). Las pérdidas no sirvieron para elegir: $L_\pi$ sube porque los pesos de AWR se concentran, no porque $\pi$ empeore. Con $\gamma=0$ las curvas se estabilizan y $Q$ medio coincide con la recompensa media de los logs; con $\gamma=0{,}9$, $Q$ y $V$ siguen creciendo al final de las 10 épocas, es decir, el bootstrapping no convergió.

## IV. RESULTADOS Y DISCUSIÓN

### Entrenamiento

Con logs `random`, la cross-entropy de validación del DT queda apenas por debajo de la de una predicción uniforme, $\log 752 \approx 6{,}62$, lo esperable con logs uniformes: el ítem registrado es casi impredecible y el modelo solo aprende la relación débil entre ítem y retorno posterior. Desde la mitad del entrenamiento la cross-entropy de train sigue bajando y la de validación no (memorización de episodios), por lo que el checkpoint se elige por validación. Con `mixto` la cross-entropy baja claramente, porque el ítem registrado fue elegido por un sistema que conocía el grupo. En ambos casos la pérdida mide imitación de los logs, no calidad de recomendación.

### Resultados con logs aleatorios (test)

Las conclusiones se apoyan en el retorno normalizado. Las métricas secundarias coinciden en los extremos pero cambian el orden en el medio: el hit rate trata igual un 4 que un 5 y un 1 que un 3, y el NDCG@10 mide solo el primer ranking. Por ejemplo, IQL π obtiene más retorno que `item_mean` con menos ítems $\geq 4$, y su primer ranking es el peor de los modelos, porque ordena por imitación reponderada y no por rating esperado.

| Modelo (grupo visible, warm-up 0) | Retorno normalizado |
|---|---|
| `group_mean` / `group_posterior` | 0,742 |
| IQL, máximo de Q ($\gamma=0$) | 0,728 |
| IQL π | 0,703 |
| `item_mean` | 0,689 |
| DT | 0,683 |

- **Ningún modelo supera a la mejor línea base.** `group_posterior` domina las cuatro condiciones. Con logs uniformes, el rating medio por grupo e ítem es un estimador insesgado y casi exacto, y esa línea base lo usa directamente.
- **El DT no personaliza.** Empata con `item_mean`, con grupo visible y oculto, y la reproduce grupo por grupo. La acción registrada no depende del grupo, y la única señal que liga ítem, grupo y retorno es débil, de modo que aprende un ranking global.
- **IQL personaliza, sobre todo el máximo de Q.** Con $\gamma=0$, $Q(s,a)$ es una regresión del rating esperado dado el estado, y su máximo equivale a un `group_mean` aprendido. Supera a $\pi$ porque, con logs uniformes, todas las acciones están bien cubiertas en todos los estados y el riesgo de extrapolación casi no aparece; $\pi$ queda atada a la distribución de comportamiento por la pérdida de AWR.
- **`popularity` queda por debajo del azar.** Con logs uniformes la frecuencia no tiene información, y la línea base recomienda siempre la misma lista arbitraria.
- **Grupo oculto.** Ningún modelo supera a `item_mean` ni se acerca a `group_posterior`, tampoco con warm-up 5: no aprendieron a inferir el grupo a partir de los ratings de la sesión. IQL π y el máximo de Q se inclinan hacia el grupo 4. Hipótesis sin verificar: (i) las recompensas no se normalizan por grupo, de modo que en estados sin grupo $V$ promedia sobre todos y las transiciones del grupo 4 (ratings altos) tienen ventajas casi siempre positivas, amplificadas por $e^{\beta u}$ con $\beta=10$; (ii) el group dropout puede ser insuficiente, y el modelo trataría "desconocido" como un noveno grupo. Pruebas posibles: normalizar la recompensa por grupo o reentrenar con más group dropout (por ejemplo 0,6).
- **$\gamma=0$ frente a $\gamma=0{,}9$.** No hay ventaja consistente con $\pi$, y con el máximo de $Q$, $\gamma=0{,}9$ es peor y más inestable entre semillas. En este generador un ítem no cambia los ratings futuros: el único valor secuencial es la información sobre el grupo, y ninguna variante la explota. $\gamma>0$ solo agrega bootstrapping y su error, con una $Q$ que además no convergió.
- **$\pi$ frente al máximo de $Q$.** Con logs uniformes, el máximo de $Q$ es mejor o igual a $\pi$ en todas las condiciones; la ventaja de $\pi$ aparece con logs sesgados.

### Return conditioning del DT

Se pidieron nueve retornos: los percentiles 10, 25, 50, 75, 90 y 99 de los retornos de train (46 a 89), el máximo de train (97) y dos valores fuera del soporte (107 y 117). En validación ganó $\hat R=117$, en empate práctico con 107 y 97. En test se evaluó el barrido completo con 3 semillas en las cuatro condiciones; con warm-up se compara `full_return` (los 20 pasos).

- **Funciona dentro del soporte y en ambas direcciones.** Hasta unos 80, el retorno obtenido sigue la diagonal; si se pide 46, el modelo elige deliberadamente ítems malos y queda por debajo del azar. El DT sí aprendió qué ítems llevan a retornos bajos o altos, aunque no lo use para personalizar.
- **Se satura arriba y no extrapola.** Desde unos 89 el retorno obtenido se estanca (en torno a 88), y pedir 107 o 117 no cambia nada. Elegir 117 equivale en la práctica a "pedir el máximo".
- **Incertidumbre.** El desvío entre semillas y el IC por usuario son chicos frente a las diferencias entre retornos pedidos. El IC es más angosto en el centro del soporte: el DT actúa como controlador, porque $\hat R_t$ se descuenta con cada rating revelado y el modelo compensa en los pasos siguientes; en los extremos ya no puede.
- **Por grupo.** Cada grupo tiene su propio techo, que sigue su generosidad, y algunos tienen piso (el grupo 4 casi no tiene ítems que puntúe bajo). El grupo 7 se aparta de la diagonal ya en 81, de modo que para él pedir 81 es extrapolación aunque esté dentro del soporte global. En normalizado, el techo de cada grupo queda por debajo de `group_mean`: pedir más retorno no alcanza para personalizar.
- **Límites.** Con warm-up 5 el techo baja, porque 5 de los 20 ítems salen al azar. Con grupo oculto, al modelo le cuesta bajar el retorno, ya que sin el grupo no sabe qué ítems son malos para ese usuario. Con logs `mixto` (solo en validación) este efecto es mucho más fuerte: con grupo visible el DT imita las sesiones malas del sistema anterior para ese grupo, y sin él no puede apuntar a los ítems malos del usuario.

### Calidad de los logs: resultados con `mixto`

DT e IQL se reentrenaron con los logs `mixto` (3 semillas). IQL usa los hiperparámetros elegidos con logs `random`, el retorno pedido al DT se volvió a elegir en validación ($\hat R=99$, el máximo de train con estos logs) y las líneas base se ajustaron con los mismos logs, agregando el sistema anterior con $\epsilon=0$.

| Modelo (grupo visible) | Retorno normalizado |
|---|---|
| IQL π | 0,737 |
| DT | 0,729 |
| `sistema_anterior_eps0` | 0,593 |

- **Las líneas base cambian por sesgo de selección.** `popularity` pasa de −0,06 a 0,69 y supera a `item_mean`, porque lo más mostrado es lo que el sistema anterior consideraba bueno. `item_mean` baja de 0,689 a 0,672: cada ítem se mostró sobre todo a los grupos que lo valoran bien, y el sesgo es mayor en los ítems de nicho, de modo que cambia el orden y no solo el nivel de las medias. `group_mean` casi no cambia, porque condicionar por grupo elimina el sesgo.
- **El DT ahora personaliza.** Las sesiones de retorno alto son las del sistema anterior explotando según el grupo, así que imitarlas significa elegir lo bueno para ese grupo.
- **IQL π es el mejor modelo y empata con `group_mean`.** AWR parte de una política de comportamiento ya buena y la mejora reponderando por ventaja.
- **Todos los modelos superan al sistema generador, igual que las líneas base.** Por dos razones: eligen de forma determinística el ítem de mayor puntaje, mientras que el sistema anterior muestrea con $\text{softmax}(\mu/\tau)$; y `mixto` mezcla sesiones de distinta calidad, incluidas aleatorias, que los métodos offline pueden recombinar.
- **El máximo de Q con $\gamma=0{,}9$ colapsa con grupo oculto** (0,580 ± 0,030). Con logs sesgados la cobertura por estado es despareja: sin el grupo, $Q$ sobreestima ítems poco cubiertos, el máximo los elige y el bootstrapping propaga el error. $\pi$, entrenada solo con acciones registradas, no sufre este problema. Es el error de extrapolación que IQL evita al entrenar y que el máximo de $Q$ reintroduce al recomendar.
- **Entre datasets** (valores de referencia del protocolo; no se corrió Goodreads), `item_mean` rinde mucho mejor en Netflix que en Goodreads: un ranking global sirve si los grupos coinciden en qué ítems son buenos, y en Netflix las correlaciones de gustos entre grupos son siempre positivas.

### Comparación DT vs. IQL

| | DT | IQL |
|---|---|---|
| Mecanismo | imita trayectorias condicionado por el retorno | estima valores y extrae una $\pi$ con ventaja positiva dentro del soporte |
| Qué necesita de los logs | que las trayectorias de retorno alto difieran por sus acciones | cobertura de acciones por estado |
| Resultado observado | con logs `random` no personaliza (≈ `item_mean`); con `mixto` personaliza | personaliza con ambos logs; su mejor variante depende de la cobertura (máx. Q con `random`, π con `mixto`) |

Con logs uniformes, IQL aprovecha mejor la información: $Q$ aprende el rating esperado por estado y acción con todas las acciones cubiertas, mientras que el DT solo explota la correlación débil entre ítem y retorno, sin atribución por acción. Con logs de un sistema que ya personaliza, la diferencia se reduce, porque las trayectorias de retorno alto ya contienen la decisión correcta y el DT tiene algo concreto que imitar. En ambos casos, el DT ofrece un control explícito del retorno que ninguna variante de IQL brinda (aunque saturado arriba), y $\pi$ de IQL es la única opción robusta cuando la cobertura es despareja.

## V. CONCLUSIONES

- Con logs uniformes, ninguno de los dos métodos supera a las líneas base por grupo, e IQL personaliza más que el DT.
- El DT sigue al retorno pedido dentro del soporte y se satura arriba. Cada grupo tiene su propio techo y algunos tienen piso, de modo que el soporte relevante es el de cada grupo y no el global.
- Con logs de un sistema anterior, ambos superan con amplitud a ese sistema y quedan a la par de `group_mean`.
- Ninguno aprendió a inferir el grupo durante la sesión como lo hace `group_posterior`; este es el principal margen de mejora.
- La comparación $\gamma=0$ frente a $\gamma=0{,}9$ no es sólida: con $\gamma=0$ se obtiene un valor convergente, mientras que con $\gamma=0{,}9$, $Q$ y $V$ siguen creciendo al final de las 10 épocas, lo que sesga la comparación. Un resultado robusto requiere más épocas hasta estabilizar $Q$ y $V$.

**Límites.** Los datos son sintéticos y el rating depende solo del grupo y del ítem, sin efectos de orden, por lo que los modelos no aprovechan valor secuencial. El simulador usa usuarios de test con ratings completos y no modela abandono, así que los resultados miden retorno simulado y no comportamiento real. La selección en validación es aproximada, porque su catálogo difiere del de test, y los hiperparámetros de IQL para `mixto` se tomaron del barrido con `random`. Con 3 semillas y 200 usuarios por grupo, las diferencias chicas por grupo no son concluyentes. Queda pendiente verificar la convergencia de $Q$ con $\gamma=0{,}9$, poner a prueba las hipótesis sobre el grupo oculto y evaluar otros datasets además de Netflix.

## REFERENCIAS

- Afsar, M. M., Crump, T., & Far, B. (2022). Reinforcement learning based recommender systems: A survey. *ACM Computing Surveys, 55*(7).
- Chen, L., Lu, K., Rajeswaran, A., et al. (2021). Decision Transformer: Reinforcement learning via sequence modeling. *NeurIPS 34*.
- Chen, M., Beutel, A., Covington, P., et al. (2019). Top-K off-policy correction for a REINFORCE recommender system. *WSDM*.
- Fujimoto, S., Meger, D., & Precup, D. (2019). Off-policy deep reinforcement learning without exploration. *ICML*.
- Kostrikov, I., Nair, A., & Levine, S. (2022). Offline reinforcement learning with Implicit Q-Learning. *ICLR*.
- Levine, S., Kumar, A., Tucker, G., & Fu, J. (2020). Offline reinforcement learning: Tutorial, review, and perspectives on open problems. *arXiv:2005.01643*.
- Peng, X. B., Kumar, A., Zhang, G., & Levine, S. (2019). Advantage-weighted regression: Simple and scalable off-policy reinforcement learning. *arXiv:1910.00177*.
- Shani, G., Heckerman, D., & Brafman, R. I. (2005). An MDP-based recommender system. *JMLR, 6*.
