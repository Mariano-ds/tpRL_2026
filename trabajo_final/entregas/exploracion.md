# Exploración de los datos — TP Decision Transformer e IQL

Complemento de la sección 1.2 de `reporte.md`. Dataset Netflix, logs originales (política de registro uniforme), usuarios de train después de la partición `split_by_user` (90 % de train, semilla 0).

**La política de registro no informa sobre la calidad.**
- El rating medio es prácticamente constante a lo largo de la trayectoria: 3,226 en las posiciones 0–9, 3,215 en 10–24, 3,216 en 25–49, 3,217 en 50–99 y 3,209 en 100–199. No hay tendencia temporal ni efectos de orden.
- La correlación entre la frecuencia de un ítem y su rating medio es **−0,04**: aparecer mucho no indica ser bueno. Las dos cosas son lo esperable con una política de registro uniforme.
- Consecuencia anticipada: con estos logs, `popularity` no debería superar al azar, y la frecuencia de un ítem no le da al DT ninguna pista de calidad.

**Distribución de ratings.**
- Global: media 3,215, desvío 1,337, mediana 3. Proporciones de 1 a 5: 13,9 %, 18,0 %, 22,2 %, 24,6 % y 21,3 %.
- Por grupo, la media va de **2,12** (grupo 7) a **4,16** (grupo 4):

  | Grupo | 4 | 0 | 1 | 6 | 2 | 5 | 3 | 7 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Media | 4,16 | 3,78 | 3,39 | 3,34 | 3,12 | 3,01 | 2,84 | 2,12 |
  | Desvío | 0,99 | 1,16 | 1,27 | 1,27 | 1,22 | 1,29 | 1,28 | 1,15 |
  | % de ratings ≥ 4 | 78 % | 65 % | 52 % | 49 % | 40 % | 38 % | 33 % | 14 % |

  Los grupos 4 y 0 son "generosos", el grupo 7 es muy exigente (el 38 % de sus ratings son 1), y los grupos 1, 6, 2 y 5 quedan cerca de la distribución global. Los desvíos por grupo (≈ 1–1,3) hacen que las distribuciones se solapen: los grupos se distinguen por tendencia, no de forma tajante.
- Consecuencia: el retorno crudo de una sesión depende mucho del grupo, lo que justifica la métrica normalizada. Además, el retorno alcanzable difiere entre grupos, algo importante para el return conditioning (sección 6 de `reporte.md`).

**Ítems por usuario.**
- Media 112, mediana 112, rango 25–200 (5 % de los usuarios con 33 o menos y 5 % con 192 o más).
- La distribución es casi uniforme e igual en todos los grupos (medianas de 109 a 114).
- No hay longitudes tope, y el 10 % de usuarios con más ítems aporta solo el 17,1 % de las interacciones: ningún subconjunto de usuarios domina los datos.
- Con episodios de 20 pasos, un usuario aporta entre 1 y 10 episodios (≈ 5 en promedio), y los grupos quedan representados de forma pareja.

**Diferencias de gustos entre grupos.** Se calculó la correlación entre los ratings medios por ítem de cada par de grupos, usando solo las medias con al menos 20 ratings, y la diferencia media de escala entre pares. Con los usuarios de train después de la partición, los 752 ítems tienen al menos 20 ratings en cada grupo:
- **Correlaciones todas positivas pero moderadas:** de 0,33 a 0,81, con mediana 0,56. Los grupos coinciden en parte sobre qué ítems son buenos, pero no del todo.
- **Bloques de grupos parecidos:** {0, 1, 3} (0,71–0,81) y {0, 2, 4, 6} (0,64–0,81; el par 2–6 llega a 0,81). El grupo 0 hace de puente entre los dos bloques.
- **Grupos más distintos:** el grupo 5 correlaciona ≤ 0,51 con todos los demás, y el grupo 7 entre 0,33 y 0,66. Son los grupos donde un ranking global debería rendir peor.
- **Escala:** la diferencia media entre pares llega a 2,03 puntos (grupo 4 frente a grupo 7) y es casi transitiva: 4 > 0 > 1 ≈ 6 > 2 > 5 ≈ 3 > 7.

Los dos mapas separan dos efectos:
- **Gustos:** qué ítems prefiere cada grupo, que es lo que vuelve útil personalizar.
- **Escala:** cuán generoso es cada grupo, que no cambia el orden de los ítems pero sí el retorno crudo.

**Conclusiones que se usan después:**
1. Con logs uniformes, la frecuencia de un ítem no informa sobre su calidad, y las acciones registradas no dependen del grupo.
2. El rating depende solo del grupo y del ítem, no del orden ni del historial. El único valor secuencial es la información que se gana sobre el grupo.
3. Los grupos difieren en escala y en gustos. Conocer el grupo es saber casi todo lo que se puede saber del usuario.
