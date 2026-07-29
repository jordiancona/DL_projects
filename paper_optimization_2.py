
import random as rd
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy

# --- CONFIGURACIÓN GLOBAL DEL PROBLEMA ---

NUM_ISLAS = 4  # Número de islas
INDIVIDUOS_POR_ISLA = 20  # Individuos por isla
DIAS = 50 # Días simulados
NUM_GENERACIONES = 50  # Generaciones por simulación
TASA_MUTACION = 0.1
TASA_CRUZA = 0.8
FRECUENCIA_MIGRACION = 10  # Cada cuántas generaciones se realiza migración
NUM_MIGRANTES = 2  # Número de individuos migrantes por evento

COLORES = [0, 1, 2]  # Colores posibles de papel
GROSORES = [1, 2]  # Gramajes posibles
TON_MIN = 10
TON_MAX = 50

# Costos e ingresos de ejemplo
COSTOS_COLOR = {0: 100, 1: 110, 2: 120}
INGRESOS_COLOR = {0: 200, 1: 220, 2: 230}
COSTOS_GRAMAJE = {1: 10, 2: 20}
INGRESOS_GRAMAJE = {1: 30, 2: 50}
COSTOS_CAMBIO = {(0, 1): 50, (1, 0): 80, (0, 2): 100, (2, 0): 120, (1, 2): 60, (2, 1): 60}
MULTA_COLOR = {0: 500, 1: 500, 2: 500}
DEMANDA = {0: 300, 1: 200, 2: 100}
COSTO_FINANCIERO = 5
COSTO_COMERCIAL = 10
REQUISITO_COLOR = {0: 0.2, 1: 0.2, 2: 0.2}


# --- Generar un individuo válido ---
def generar_individuo():
    return [(rd.choice(COLORES), rd.choice(GROSORES), rd.randint(TON_MIN, TON_MAX))for _ in range(DIAS)]

# --- Función de evaluación de aptitud ---
def calcular_aptitud(individuo):
    utilidad = 0
    dias_color = {c: 0 for c in COLORES}
    inventario_color = {c: 0 for c in COLORES}

    for i, (color, gramaje, cantidad) in enumerate(individuo):
        ingreso = (INGRESOS_COLOR[color] + INGRESOS_GRAMAJE[gramaje]) * cantidad
        costo = (COSTOS_COLOR[color] + COSTOS_GRAMAJE[gramaje]) * cantidad
        utilidad += ingreso - costo

        dias_color[color] += 1
        inventario_color[color] += cantidad

        # Costo de cambio de color
        if i > 0:
            color_ant = individuo[i - 1][0]
            if color_ant != color:
                costo_cambio = COSTOS_CAMBIO.get((color_ant, color), 70)
                utilidad -= costo_cambio

    # Penalización por no cumplir con el porcentaje mínimo de producción por color (en mitad del período)
    periodo_medio = DIAS // 2
    for color in COLORES:
        dias_en_mitad = sum(1 for i in range(periodo_medio) if individuo[i][0] == color)
        if dias_en_mitad < REQUISITO_COLOR[color] * periodo_medio:
            utilidad -= MULTA_COLOR[color]

    # Penalizaciones por exceso o falta de inventario
    for color in COLORES:
        if inventario_color[color] > DEMANDA[color]:
            utilidad -= (inventario_color[color] - DEMANDA[color]) * COSTO_FINANCIERO
        else:
            utilidad -= (DEMANDA[color] - inventario_color[color]) * COSTO_COMERCIAL

    return utilidad

# SELECCION
def tournament_selection(poblacion, k=3):
    """Selecciona un individuo mediante torneo de tamaño k"""
    candidatos = rd.sample(poblacion, k)
    return max(candidatos, key=lambda ind: ind['aptitud'])

def ruleta_seleccion(poblacion, fitness):
    fitness_total = sum(fitness)
    probabilidad = [f / fitness_total for f in fitness]
    acumulada = np.cumsum(probabilidad)
    seleccionados = []
    
    for _ in range(len(poblacion)):
        r = np.random.rand()
        for i, p in enumerate(acumulada):
            if r <= p:
                seleccionados.append(poblacion[i])
                break
    return seleccionados

# CRUZA
def cruza_un_punto(padre1, padre2):
    punto = rd.randint(1, len(padre1) - 1)
    hijo1 = padre1['cromosoma'][:punto] + padre2['cromosoma'][punto:]
    hijo2 = padre2['cromosoma'][:punto] + padre1['cromosoma'][punto:]
    return hijo1, hijo2

def cruza_dos_puntos(padre1, padre2):
    """Cruza de un punto entre dos padres"""
    punto = rd.randint(1, DIAS - 2)
    hijo1 = padre1['cromosoma'][:punto] + padre2['cromosoma'][punto:]
    hijo2 = padre2['cromosoma'][:punto] + padre1['cromosoma'][punto:]
    return hijo1, hijo2 

# Paso 4: Lógica de evolución por isla
def mutacion(cromosoma):
    """Mutación por cambio aleatorio de color, gramaje o cantidad"""
    nuevo = deepcopy(cromosoma)
    for i in range(DIAS):
        if rd.random() < TASA_MUTACION:
            nuevo[i] = (
                rd.choice(COLORES),
                rd.choice(GROSORES),
                rd.randint(TON_MIN, TON_MAX)
            )
    return nuevo

# --- Inicialización de población de una isla ---
def inicializar_isla():
    """Crea una isla con individuos aleatorios y les evalúa la aptitud"""
    isla = []
    for _ in range(INDIVIDUOS_POR_ISLA):
        cromosoma = generar_individuo()
        aptitud = calcular_aptitud(cromosoma)
        isla.append({'cromosoma': cromosoma, 'aptitud': aptitud})
    return isla

# --- Evolución de una isla por una generación ---
def evolucionar_isla(poblacion, aptitudes, seleccion = 'torneo', cruza = 'un_punto'):
    """Evoluciona una población aplicando selección, cruza y mutación"""
    nueva = []
    while len(nueva) < INDIVIDUOS_POR_ISLA:
        padre1 = tournament_selection(poblacion)
        padre2 = tournament_selection(poblacion)

        if rd.random() < TASA_CRUZA:
            hijo1_crom, hijo2_crom = cruza_un_punto(padre1, padre2)
        else:
            hijo1_crom = padre1['cromosoma'][:]
            hijo2_crom = padre2['cromosoma'][:]

        if rd.random() < TASA_MUTACION:
            hijo1_crom = mutacion(hijo1_crom)
            hijo2_crom = mutacion(hijo2_crom)

        hijo1 = {'cromosoma': hijo1_crom, 'aptitud': calcular_aptitud(hijo1_crom)}
        hijo2 = {'cromosoma': hijo2_crom, 'aptitud': calcular_aptitud(hijo2_crom)}

        nueva.append(hijo1)
        if len(nueva) < INDIVIDUOS_POR_ISLA:
            nueva.append(hijo2)

    return nueva

# Paso 5: Implementar migración en anillo entre islas
def migrar_anillo(islas):
    """Realiza migración entre islas en estructura de anillo"""
    nuevas_islas = deepcopy(islas)
    for i in range(NUM_ISLAS):
        origen = islas[i]
        destino_idx = (i + 1) % NUM_ISLAS
        destino = nuevas_islas[destino_idx]

        # Selección de migrantes: los mejores
        migrantes = sorted(origen, key=lambda x: x['aptitud'], reverse=True)[:NUM_MIGRANTES]

        # Reemplazo de los peores en la isla destino
        destino_ordenado = sorted(destino, key=lambda x: x['aptitud'])
        destino_ordenado[:NUM_MIGRANTES] = deepcopy(migrantes)

        nuevas_islas[destino_idx] = destino_ordenado

    print("Migración realizada entre islas.")
    return nuevas_islas

# Paso 6: Ejecución del sistema completo y visualización de resultados

def ejecutar_simulacion_multiisla(seleccion = 'torneo', cruza = 'un_punto'):
    historico_mejores = [[] for _ in range(NUM_ISLAS)]
    historico_medias = [[] for _ in range(NUM_ISLAS)]
    historico_q1 = [[] for _ in range(NUM_ISLAS)]
    historico_q3 = [[] for _ in range(NUM_ISLAS)]
    eventos_migracion = []

    # Inicializar islas
    islas = [inicializar_isla() for _ in range(NUM_ISLAS)]

    for gen in range(NUM_GENERACIONES):
        print(f"\n📘 Generación {gen}")

        for i, isla in enumerate(islas):
            aptitudes = [ind['aptitud'] for ind in isla]
            mejor = max(aptitudes)
            media = np.mean(aptitudes)

            historico_mejores[i].append(mejor)
            historico_medias[i].append(media)

            print(f" Isla {i}: Mejor = {mejor:.2f}, Media = {media:.2f}")

        # Evolución de cada isla
        islas = [evolucionar_isla(isla, aptitudes, seleccion, cruza) for isla in islas]

        # Migración estática cada N generaciones
        if gen % FRECUENCIA_MIGRACION == 0 and gen != 0:
            eventos_migracion.append(gen)
            islas = migrar_anillo(islas)

    # --- Visualización ---
    fig, axs = plt.subplots(NUM_ISLAS, 1, figsize=(12, 3 * NUM_ISLAS), sharex=True)
    for i in range(NUM_ISLAS):
        axs[i].plot(historico_mejores[i], label='Mejor', lw=0.8, c = 'r')
        axs[i].plot(historico_medias[i], label='Media', lw = 0.8, c = 'k')
        axs[i].set_title(f'Isla {i}')
        axs[i].set_ylabel('Aptitud')
        axs[i].legend()
        for g in eventos_migracion:
            axs[i].axvline(x=g, color='red', linestyle=':', alpha=0.3)
    axs[-1].set_xlabel('Generación')
    plt.tight_layout()
    plt.savefig(f'utilidad_{seleccion}_{cruza}_{DIAS}.png')
    plt.close()

    return islas

# Ejecutar simulación
metodos = {'seleccion': ['ruleta', 'torneo'],
           'cruza': ['un_punto', 'dos_puntos']}
for sel in metodos['seleccion']:
    for cruz in metodos['cruza']:
        ejecutar_simulacion_multiisla(sel, cruz)
