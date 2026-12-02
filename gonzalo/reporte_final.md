# Recomendación con RL offline sobre logs de Netflix: Decision Transformer e Implicit Q-Learning frente a líneas base simples

Diplomatura en Ciencia de Datos 2026 · Optativa Aprendizaje por Refuerzo

BAGGINI, Mariano; LESCANO, Juliana; PEREZ, Gonzalo 

---

## RESUMEN

Este trabajo evalúa si un Decision Transformer (DT) y un Implicit Q-Learning (IQL), entrenados con logs de Netflix (3 semillas por modelo), pueden construir un recomendador competitivo frente a baselines simples. La evaluación usa sesiones simuladas de 20 pasos en cuatro condiciones (grupo visible u oculto, warm-up 0 o 5). Con los logs originales (aleatorios), ningún modelo supera a `group_mean` ni a `group_posterior`: el DT empata con `item_mean` y no personaliza, mientras que IQL sí lo hace, con su mejor variante en el máximo de Q con $\gamma = 0$. El DT sigue el retorno pedido hasta unos 80 y luego se satura. Con logs `mixto`, ambos superan ampliamente al sistema generador de los datos, e IQL π queda empatado con `group_mean`. El máximo de Q con $\gamma = 0{,}9$ colapsa con grupo oculto, síntoma de error de extrapolación. Un error en el recorte de gradientes de IQL se detectó y corrigió; los resultados son de la corrida corregida.

## I. INTRODUCCIÓN

Los sistemas de recomendación suelen entrenarse para predecir la próxima interacción de forma aislada, pero una sesión es una secuencia: lo que se muestra ahora condiciona lo que el usuario hará y valorará después. Este trabajo estudia si dos algoritmos de aprendizaje por refuerzo (RL) offline, DT e IQL, pueden aprender a recomendar únicamente a partir de logs históricos de Netflix, sin interactuar con usuarios reales. El objetivo es compararlos con baselines simples (`item_mean`, `group_mean`, `group_posterior`, `popularity`) en sesiones simuladas de 20 pasos, con grupo de usuario visible u oculto, warm-up de 0 o 5 pasos, y logs originales (aleatorios) o `mixto`.

Recomendar puede formularse como un proceso de decisión de Markov: el estado es el historial de la sesión, la acción es el ítem mostrado y la recompensa es la valoración del usuario (Shani et al., 2005), lo que permite optimizar el retorno acumulado y no la respuesta inmediata (Afsar et al., 2022). Como probar políticas en producción es costoso y riesgoso, se recurre a datos registrados (Chen et al., 2019), es decir, a RL offline (Levine et al., 2020). Su desafío central es el error de extrapolación: los métodos basados en valores sobreestiman acciones poco presentes en los datos y el bootstrapping propaga ese error (Fujimoto et al., 2019).

Los dos algoritmos lo abordan de manera distinta. IQL (Kostrikov et al., 2022) nunca evalúa acciones fuera de los datos: estima $V$ por regresión de expectil, entrena $Q$ por diferencias temporales y extrae la política por regresión ponderada por ventaja (Peng et al., 2019). El DT (Chen et al., 2021) replantea el RL como modelado de secuencias: un transformer causal predice la acción condicionado al retorno deseado, sin funciones de valor ni bootstrapping. Ambos se ajustan a la recomendación porque el historial de la sesión actúa como estado y los logs ya contienen trayectorias (ítem, valoración). Además, el DT permite controlar el retorno pedido, e IQL permite comparar $\gamma = 0$ (valoración inmediata) con $\gamma > 0$ (valor secuencial).

## II. MARCO TEÓRICO

### Dataset

Se usó el conjunto sintético de Netflix con 8 grupos: 16.000 usuarios de train (2.000 por grupo), 752 películas y entre 25 y 200 ratings enteros (1 a 5) por usuario, generados por una política de registro uniforme. Train se divide por usuario, estratificado por grupo, en 90 % para ajuste y 10 % para validación (semilla 0), y la partición de ajuste (14.400 usuarios) se transforma a formato largo (1.615.959 interacciones). Test tiene 1.600 usuarios nuevos (200 por grupo) con rating para los 752 ítems, y se usó una vez por corrida: la segunda corrida se hizo para corregir un error de IQL (sección III). Los parámetros del generador (`groups/*.csv`) solo se usaron para análisis.

La exploración mostró que, con logs uniformes, la frecuencia de un ítem no informa sobre su calidad (correlación −0,04) y las acciones registradas no dependen del grupo. Los grupos difieren en escala (rating medio de 2,12 en el grupo 7 a 4,16 en el grupo 4) y en gustos (correlaciones entre grupos siempre positivas, de 0,33 a 0,81), por lo que se usa una métrica normalizada. Además, el rating depende solo del grupo y del ítem, no del historial: el único valor secuencial posible es la información que se gana sobre el grupo.

### Planteo como MDP

Cada episodio es una sesión de 20 recomendaciones y el retorno es la suma de los ratings. Se aprende offline, solo de los registros de la política de comportamiento.

| Elemento | Definición |
|---|---|
| Estado $s_t$ | grupo (o "desconocido"), ítems mostrados y ratings revelados hasta $t-1$, paso $t$ |
| Acción $a_t$ | ítem todavía no mostrado en la sesión |
| Recompensa $r_t$ | rating de $a_t$, revelado después de mostrarlo |
| Transición | se agrega $(a_t, r_t)$ al historial |
| Horizonte | 20 pasos; el último es terminal |
| Descuento $\gamma$ | DT: no usa. IQL: $\gamma \in \{0;\,0{,}9\}$. El retorno evaluado es la suma sin descontar |

Las trayectorias se cortan en episodios de 20 pasos y el retorno pendiente $\hat R_t = r_t + \dots + r_{19}$ se calcula dentro del episodio (escala 20–100). El retorno medio de train es 64,3 con logs `random` y 74,6 con `mixto`.

### Protocolo de evaluación

En cada paso la política devuelve un puntaje por ítem; el protocolo descarta los ya mostrados, elige el de mayor puntaje y recién entonces revela su rating, sin que la política acceda a los ratings ocultos. Se evalúan cuatro condiciones: grupo visible u oculto (cold-start estricto), cada una con warm-up 0 o con 5 ítems iniciales al azar, y en estos casos se cuentan solo los 15 pasos decididos por la política. La métrica principal es el retorno normalizado (0 para el azar, 1 para el oráculo); las secundarias son hit rate (ratings $\geq 4$) y NDCG@10 del primer paso. Cada usuario se evalúa con 3 semillas de sesión, con IC 95 % por usuario, y la dispersión entre 3 semillas de entrenamiento se reporta aparte. La validación, con catálogo restringido a los ítems de cada usuario (no comparable con test), sirvió para elegir los hiperparámetros.

| Línea base | Qué hace |
|---|---|
| `random` | elige al azar; es la política de registro y define el 0 |
| `popularity` | ordena por frecuencia en los logs |
| `item_mean` | ordena por rating medio del ítem (mismo ranking para todos) |
| `group_mean` | rating medio en el grupo, si es visible |
| `group_posterior` | infiere el grupo con los ratings observados |
| `sistema_anterior_eps0` | solo con `mixto`: el sistema que generó los logs, sin exploración |

### Decision Transformer (DT)

El DT (Chen et al., 2021) modela cada episodio como una secuencia causal de tripletas $(\hat R_t, s_t, a_t)$ y predice $a_t$ desde la salida del token $s_t$, sin acceso a $a_t$ ni a $r_t$. Condicionado a un retorno objetivo alto, imita las trayectorias más exitosas de los datos sin exploración en línea, aunque la implementación de este trabajo no garantiza ese comportamiento.

### Implicit Q-Learning (IQL)

Q-learning clásico usa el máximo sobre todas las acciones en el objetivo de Bellman; en offline ese máximo incluye acciones casi ausentes de los datos, cuyo $Q$ está mal estimado, y un error optimista se elige y se propaga. IQL evalúa $Q$ solo en acciones registradas. Reemplaza el máximo por una regresión de expectil que, con $\tau > 0{,}5$, penaliza más quedarse por debajo que pasarse, de modo que $V(s)$ se acerca al mejor valor visto en los datos:

$$L_V = \mathbb{E}\left[\,|\tau - \mathbb{1}(u<0)|\,u^2\right],\quad u = \bar Q(s,a) - V(s)$$

$$L_Q = \mathbb{E}\left[\left(r + \gamma(1-\text{terminal})\,V(s') - Q(s,a)\right)^2\right]$$

La política se extrae con regresión ponderada por ventaja (AWR; Peng et al., 2019), un behavior cloning donde cada ejemplo pesa $e^{\beta(\bar Q - V)}$, truncado en $w_{\max}$:

$$L_\pi = \mathbb{E}\left[\min\!\left(e^{\beta(\bar Q(s,a)-V(s))},\,w_{\max}\right)\cdot\left(-\log\pi(a\mid s)\right)\right]$$

Con $\beta \approx 0$ equivale a behavior cloning; con $\beta$ grande el peso se concentra en las acciones de mayor ventaja. Como $\pi$ solo se entrena con acciones del dataset, permanece dentro del soporte, diferencia clave frente a tomar el máximo de $Q$. Una red objetivo $\bar Q$ (promedio de Polyak) estabiliza el entrenamiento.

## III. METODOLOGÍA

### Decision Transformer

La implementación (`modelos/dt.py`) usa tokens intercalados de dimensión 128: $\hat R_t/100$ con capa lineal; $s_t$ como embedding del grupo (8 grupos + "desconocido") más el último rating revelado, centrado como $(r-3)/2$; y $a_t$ como embedding del ítem. El estado es mínimo porque los ítems previos ya aparecen en los tokens $a_{<t}$. A cada token se le suman embeddings de paso y de tipo. El transformer tiene 3 capas, 4 cabezas, GELU y pre-normalización, con dropout 0 por costo computacional; la regularización queda a cargo del weight decay y de la selección del checkpoint por cross-entropy de validación.

Con máscara causal, las logits de $a_t$ se leen de la salida de $s_t$, que no ve $a_t$ (un test de no fuga lo verifica). Las logits comparten pesos con la tabla de embeddings de ítems y enmascaran con $-\infty$ los ya mostrados. La pérdida es la cross-entropy del ítem registrado. Para soportar el grupo oculto, el 30 % de los episodios de cada lote se entrena con el grupo reemplazado por "desconocido" (*group dropout*); IQL usa el mismo mecanismo. Se entrenó con AdamW (lr 1e-3, weight decay 0,1), `OneCycleLR`, recorte de gradiente en 1,0, lotes de 256 episodios y 10 épocas, conservando el checkpoint de menor cross-entropy de validación. En inferencia, $\hat R_k$ es el objetivo menos los ratings ya revelados (incluido el warm-up).

### IQL

Un codificador del historial (`modelos/iql.py`) representa cada par (ítem, rating) como embedding del ítem más el rating centrado, suma el grupo a todas las posiciones y procesa la secuencia con una GRU. Con $k$ pares devuelve $k+1$ estados, donde $h_t$ resume los pasos previos a $t$ y $h_{t+1}$ sirve como $s'$ en el objetivo de $Q$. $Q$, $V$ y $\pi$ son tres redes independientes, cada una con su codificador y una cabeza MLP, así que cada pérdida mueve solo su red ($V(s')$ entra con `detach()`, y $\bar Q$ y los pesos de AWR se calculan sin gradiente).

Las recompensas se transforman como $r' = (r-3)/2$, lo que fija la escala de las ventajas y el efecto de $\beta$. El último paso es terminal. $\bar Q$ se actualiza tras cada paso con $\lambda = 0{,}005$ y los pesos de AWR se truncan en 100. Se usaron tres Adam independientes (lr 3e-4), recorte de la norma del gradiente en 1,0 por red, lotes de 256, 10 épocas y el último checkpoint, ya que las pérdidas no miden calidad. `IQLPolicy` ordena por las logits de $\pi$ (`mode="pi"`) o por $Q(s_t,\cdot)$ (`mode="q"`).

**Barrido en validación.** Se barrieron $\gamma \in \{0;\,0{,}9\}$, $\tau \in \{0{,}7;\,0{,}9\}$ y $\beta \in \{3;\,10\}$. Se eligió $\gamma=0$, $\tau=0{,}7$, $\beta=10$, y se conservó la mejor configuración con $\gamma=0{,}9$ para compararlas. $\tau$ y $\beta$ casi no influyen: las diferencias son del orden de la dispersión entre semillas. Con $\gamma=0$ el máximo de $Q$ no depende de ellos, porque el objetivo de $Q$ es solo $r$; con $\gamma=0{,}9$ depende de $\tau$ (a través de $V(s')$) pero no de $\beta$. Con $\gamma=0$ las curvas se estabilizan, pero con $\gamma=0{,}9$ $Q$ y $V$ siguen creciendo tras 10 épocas: el bootstrapping no convergió.

**Error detectado y corregido.** En una primera corrida, el recorte de gradientes se aplicaba sobre $V$, $Q$ y $\pi$ juntos. Con $\beta=10$, el gradiente grande de $\pi$ achicaba también el de $Q$, y el máximo de $Q$ con $\gamma=0$ variaba con $\beta$, algo que la teoría descarta. Se pasó a recortar cada red por separado, se agregó un test que exige que $Q$ no dependa de $\tau$ ni de $\beta$ con $\gamma=0$, y se repitieron todos los experimentos. El DT y las líneas base dieron exactamente lo mismo, y la selección de hiperparámetros no cambió. Los resultados que siguen son los de la corrida corregida.

## IV. RESULTADOS Y DISCUSIÓN

### Entrenamiento

Con logs `random`, la cross-entropy de validación del DT queda apenas por debajo de la uniforme ($\log 752 \approx 6{,}62$): el ítem registrado es casi impredecible. Desde la mitad del entrenamiento la de train baja y la de validación no (memorización), por lo que el checkpoint se elige por validación. Con `mixto` baja claramente, porque el ítem fue elegido por un sistema que conocía el grupo. En ambos casos la pérdida mide imitación, no calidad de recomendación.

### Logs aleatorios (test)

Las conclusiones se apoyan en el retorno normalizado; el hit rate y el NDCG@10 coinciden en los extremos pero cambian el orden intermedio (IQL π obtiene más retorno que `item_mean` con menos ítems $\geq 4$ y el peor primer ranking, porque ordena por imitación reponderada).

| Modelo (grupo visible, warm-up 0) | Retorno normalizado |
|---|---|
| `group_mean` / `group_posterior` | 0,742 |
| IQL, máximo de Q ($\gamma=0$) | 0,728 |
| IQL π | 0,704 |
| `item_mean` | 0,689 |
| DT | 0,683 |

- **Ningún modelo supera a `group_posterior`**, que domina las cuatro condiciones: con logs uniformes, el rating medio por grupo e ítem es un estimador casi exacto.
- **El DT no personaliza.** Empata con `item_mean` con grupo visible y oculto, porque la acción registrada no depende del grupo y la señal entre ítem, grupo y retorno es débil.
- **IQL personaliza, sobre todo el máximo de Q,** que es el mejor modelo en las cuatro condiciones. Con $\gamma=0$, $Q$ regresa el rating esperado y su máximo equivale a un `group_mean` aprendido. Supera a $\pi$ porque con logs uniformes todas las acciones están cubiertas y el riesgo de extrapolación casi no aparece, mientras que $\pi$ queda atada a la distribución de comportamiento.
- **`popularity` queda bajo el azar:** con logs uniformes la frecuencia no tiene información.
- **Grupo oculto.** Ningún modelo supera a `item_mean`, tampoco con warm-up 5: no aprendieron a inferir el grupo desde los ratings. IQL se inclina hacia el grupo 4. Hipótesis sin verificar: las recompensas no se normalizan por grupo, de modo que sin grupo las ventajas del grupo 4 (ratings altos) son casi siempre positivas y $e^{\beta u}$ las amplifica; o el group dropout es insuficiente y "desconocido" se trata como un noveno grupo.
- **$\gamma=0$ frente a $\gamma=0{,}9$.** $\gamma=0{,}9$ no mejora en ninguna condición: con $\pi$ empata con grupo visible y es peor con grupo oculto, y el máximo de $Q$ es peor e inestable. Como un ítem no altera los ratings futuros, $\gamma>0$ solo agrega bootstrapping y su error, con una $Q$ no convergida.

### Return conditioning del DT

Se pidieron nueve retornos: percentiles 10, 25, 50, 75, 90 y 99 de train (46 a 89), el máximo (97) y dos valores fuera de soporte (107 y 117). En validación ganó 117, en empate práctico con 107 y 97.

- **Funciona dentro del soporte y en ambos sentidos:** hasta unos 80 el retorno obtenido sigue la diagonal, y pedir 46 lleva a elegir ítems malos y quedar bajo el azar.
- **Se satura arriba (en torno a 88) y no extrapola:** pedir 107 o 117 equivale a pedir el máximo.
- **Por grupo,** cada uno tiene su techo (según su generosidad) y algunos su piso; el grupo 7 se aparta de la diagonal ya en 81. El techo de cada grupo queda bajo `group_mean`: más retorno pedido no alcanza para personalizar.
- **Límites:** con warm-up 5 el techo baja, porque 5 ítems salen al azar; con grupo oculto cuesta bajar el retorno, ya que sin el grupo no se sabe qué ítems son malos para ese usuario.

### Calidad de los logs: `mixto`

Ambos modelos se reentrenaron con `mixto` (3 semillas); IQL conservó los hiperparámetros de `random` y el retorno pedido al DT se reelegió en validación (99).

| Modelo (grupo visible) | Retorno normalizado |
|---|---|
| IQL π ($\gamma=0$) | 0,736 |
| DT | 0,729 |
| `sistema_anterior_eps0` | 0,593 |

- **El sesgo de selección cambia las líneas base.** `popularity` pasa de −0,06 a 0,69 (lo más mostrado es lo que el sistema anterior consideraba bueno) e `item_mean` baja de 0,689 a 0,672 (cada ítem se mostró sobre todo a los grupos que lo valoran). `group_mean` casi no cambia, porque condicionar por grupo elimina el sesgo.
- **El DT ahora personaliza:** las sesiones de retorno alto son las del sistema anterior explotando según el grupo.
- **IQL π es el mejor modelo y empata con `group_mean`:** AWR mejora por ventaja una política de comportamiento ya buena.
- **Todos superan al sistema generador:** eligen de forma determinística el ítem de mayor puntaje, mientras aquel muestrea con softmax, y `mixto` mezcla sesiones de distinta calidad que los métodos offline pueden recombinar.
- **El máximo de Q con $\gamma=0{,}9$ colapsa con grupo oculto (0,574 ± 0,022).** Con $\gamma=0$ también baja (0,656 ± 0,023, la mayor dispersión entre semillas). Con cobertura despareja, $Q$ sobreestima ítems poco cubiertos, el máximo los elige y el bootstrapping propaga el error. $\pi$, entrenada solo con acciones registradas, no lo sufre: es el error de extrapolación que IQL evita al entrenar y el máximo de $Q$ reintroduce al recomendar.

### Comparación DT vs. IQL

| | DT | IQL |
|---|---|---|
| Mecanismo | imita trayectorias condicionado por el retorno | estima valores y extrae una $\pi$ dentro del soporte |
| Requiere de los logs | trayectorias de retorno alto que difieran en sus acciones | cobertura de acciones por estado |
| Observado | `random`: no personaliza; `mixto`: personaliza | personaliza con ambos; mejor variante: máx. Q (`random`), π (`mixto`) |

Con logs uniformes IQL aprovecha mejor la información, porque $Q$ atribuye valor por acción con todas las acciones cubiertas, mientras el DT solo explota una correlación débil. Con logs de un sistema que ya personaliza la diferencia se reduce, porque las trayectorias de retorno alto contienen la decisión correcta. El DT ofrece además un control explícito del retorno que IQL no brinda, y $\pi$ de IQL es la opción robusta cuando la cobertura es despareja.

## V. CONCLUSIONES

- Con logs uniformes, ningún método supera a las líneas base por grupo, e IQL personaliza más que el DT.
- El DT sigue el retorno pedido dentro del soporte y se satura arriba; el soporte relevante es el de cada grupo, no el global.
- Con logs de un sistema anterior, ambos superan ampliamente a ese sistema y quedan a la par de `group_mean`.
- Ninguno aprendió a inferir el grupo durante la sesión como `group_posterior`: es el principal margen de mejora.
- La comparación $\gamma=0$ frente a $\gamma=0{,}9$ no es sólida, porque con $\gamma=0{,}9$ $Q$ y $V$ no convergieron en 10 épocas.

**Límites.** Los datos son sintéticos, con ratings que dependen solo del grupo y del ítem, y el simulador no modela abandono, por lo que los resultados miden retorno simulado y no comportamiento real. La validación es aproximada (su catálogo difiere del de test), los hiperparámetros de IQL para `mixto` provienen de `random`, y con 3 semillas y 200 usuarios por grupo las diferencias chicas no son concluyentes. Queda pendiente verificar la convergencia con $\gamma=0{,}9$, probar las hipótesis sobre el grupo oculto y evaluar otros datasets.

**Uso de IA**
Las celdas de acceso al repositorio y el código de los análisis de la exploración se elaboraron con Claude. Se verificaron las celdas con indicación de completar explícitamente (TODO) con Claude: test de no fuga, esqueleto de modelos DT e IQL. Además se revisó la implementación de máscaras y alineación de modelos. Finalmente se usó para estructurar el trabajo en su versión final para que sea modular y fácil de seguir.

Inicialmente se interactuó via prompt con Claude para ir completando de a una celda a la vez. Luego de múltiples correcciones se acumularon errores de compatibilidad entre versiones de código en distintas celdas, problema que demoraba resolver a mano. Se cambió a un uso agéntico de Claude para compatibilizar las porciones de código generadas antes y darle mejor estructura al proyecto.

## REFERENCIAS

- Afsar, M. M., Crump, T., & Far, B. (2022). Reinforcement learning based recommender systems: A survey. *ACM Computing Surveys, 55*(7).
- Chen, L., Lu, K., Rajeswaran, A., et al. (2021). Decision Transformer: Reinforcement learning via sequence modeling. *NeurIPS 34*.
- Chen, M., Beutel, A., Covington, P., et al. (2019). Top-K off-policy correction for a REINFORCE recommender system. *WSDM*.
- Fujimoto, S., Meger, D., & Precup, D. (2019). Off-policy deep reinforcement learning without exploration. *ICML*.
- Kostrikov, I., Nair, A., & Levine, S. (2022). Offline reinforcement learning with Implicit Q-Learning. *ICLR*.
- Levine, S., Kumar, A., Tucker, G., & Fu, J. (2020). Offline reinforcement learning: Tutorial, review, and perspectives on open problems. *arXiv:2005.01643*.
- Peng, X. B., Kumar, A., Zhang, G., & Levine, S. (2019). Advantage-weighted regression: Simple and scalable off-policy reinforcement learning. *arXiv:1910.00177*.
- Shani, G., Heckerman, D., & Brafman, R. I. (2005). An MDP-based recommender system. *JMLR, 6*.
