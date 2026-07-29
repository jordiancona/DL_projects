# Bin Packing Problem
import random as rd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Parámetros de las cajas y contenedores
BOX_LENGTHS = [2, 3, 5, 6, 8]  
BOX_WIDTH = 0.8                 
CONT_LENGTH = 12                
CONT_WIDTH = 2.4                
NUM_BOXES_PER_TYPE = [200, 200, 200, 200, 200]        

assert sum(NUM_BOXES_PER_TYPE) == 1000, 'La suma de las cajas no es 1000'

# Parámetros del algoritmo genético
POP_SIZE = 100
GENERATIONS = 100
CROSS_RATE = 0.7
MUT_RATE = 0.2
TOURNAMENT_SIZE = 3

def create_boxes():
    boxes = []
    for length, count in zip(BOX_LENGTHS, NUM_BOXES_PER_TYPE):
        boxes.extend([length] * count)
    rd.shuffle(boxes)
    return boxes

def evaluate(ind):
    # Evalúa un individuo (orden de cajas) calculando cuántos contenedores necesita
    ind = [box for box in ind if box is not None]
    containers = []
    current_rows = [[],[],[]]
    row_lengths = [0,0,0]
    
    for box in ind:
        placed = False
        # Intentar colocar en la fila actual
        for i in sorted(range(3), key = lambda x: row_lengths[x]):
            if row_lengths[i]+box <= CONT_LENGTH:
                current_rows[i].append(box)
                row_lengths[i] += box
                placed = True
                break

        if not placed:
            containers.append(current_rows)
            
            current_rows = [[],[],[]]
            row_lengths = [0,0,0]

            current_rows[0].append(box)
            row_lengths[0] += box
    
    if any(row for row in current_rows):
        containers.append(current_rows)
    
    return len(containers)

def tournament_selection(pop, fitness):
    """Selección por torneo"""
    selected = []
    for _ in range(2):
        candidates = rd.sample(list(zip(pop, fitness)), TOURNAMENT_SIZE)
        winner = min(candidates, key=lambda x: x[1])
        selected.append(winner[0])
    return selected[0], selected[1]

def ordered_crossover(p1, p2):
    """Cruce ordenado"""
    size = len(p1)
    a, b = rd.sample(range(size), 2)
    if a > b:
        a, b = b, a
    
    child1 = p1.copy()
    child2 = p2.copy()
    segment1 = p1[a:b]
    segment2 = p2[a:b]
    
    # Completar con los elementos faltantes en orden
    ptr1, ptr2 = b, b
    for i in range(size):
        idx = (b + i) % size
        if p2[idx] not in segment1:
            child1[ptr1 % size] = p2[idx]
            ptr1 += 1
        if p1[idx] not in segment2:
            child2[ptr2 % size] = p1[idx]
            ptr2 += 1
    
    return child1, child2

def swap_mutation(ind):
    """Mutación por intercambio"""
    for i in range(len(ind)):
        if rd.random() < MUT_RATE and ind[i] is not None:
            swap_idx = rd.randint(0, len(ind)-1)
            if ind[swap_idx] is not None:
                ind[i], ind[swap_idx] = ind[swap_idx], ind[i]
    return ind

def plot_fitness(fitness):
    generations = [h[0] for h in fitness]
    avg_fitness = [h[1] for h in fitness]
    best_fitness = [h[2] for h in fitness]

    plt.figure(figsize = (10,6))
    plt.plot(generations, avg_fitness, 'b-', label = 'mean fitness')
    plt.plot(generations, best_fitness, 'r-', label = 'best fitness')
    plt.title('Fitness evolution')
    plt.xlabel('generations')
    plt.ylabel('no. containers')
    plt.legend()
    plt.grid(True)
    plt.show()

def visualize_containers(containers):
    box_colors = {2:'blue',3:'green',5:'orange',6:'red',8:'purple'}
    for i,container in enumerate(containers,1):
        fig, ax = plt.subplots(figsize = (10,4))
        ax.set_xlim(0, CONT_LENGTH)
        ax.set_ylim(0, CONT_WIDTH)
        ax.set_title(f'Contenedor {i}')
        ax.set_xlabel('Largo (m)')
        ax.set_ylabel('Ancho (m)')
        ax.grid(True)

        rows = [[], [], []]
        row_lengths = [0, 0, 0]

        for row in container:
            for box in row:
                for idx in range(3):
                    if row_lengths[idx] + box <= CONT_LENGTH:
                        rows[idx].append(box)
                        row_lengths[idx] += box
                        break

        for row_idx, row in enumerate(rows):
            y_offset = row_idx * BOX_WIDTH
            curren_length = 0
            for box in row:
                color = box_colors.get(box, 'gray')
                ax.add_patch(Rectangle(
                    (curren_length, y_offset),
                    box, BOX_WIDTH,
                    edgecolor = 'black',
                    facecolor = color
                ))

                ax.text(
                    curren_length + box/2,
                    y_offset + BOX_WIDTH/2,
                    f'{box}m',
                    ha = 'center',
                    va = 'center',
                    color = 'white',
                    fontweight = 'bold'
                )
                curren_length += box
        handles = [Rectangle((0, 0), 1, 1, color = color) for color in box_colors.values()]
        labels = [f'{size}m' for size in box_colors.keys()]
        ax.legend(handles, labels, title = "Tamaños de cajas", loc = 'upper right')

        plt.tight_layout()
        plt.show()

def AG(mutation = 'off'):
    """Algoritmo genético principal"""
    boxes = create_boxes()
    
    pop = []
    for _ in range(POP_SIZE):
        individual = boxes.copy()
        rd.shuffle(individual)
        pop.append(individual)
    
    best_individual = None
    best_fitness = float('inf')
    fitness_history = []
    
    for gen in range(GENERATIONS):
        valid_pop = [ind for ind in pop if None not in ind]
        if not valid_pop:
            print('Población incorrecta')
            return AG()
        
        fitness = [evaluate(ind) for ind in pop]
        avg_fitness = np.mean(fitness)
        current_best = min(fitness)
        if current_best < best_fitness:
            best_fitness = current_best
            best_individual = pop[fitness.index(current_best)].copy()
        fitness_history.append((gen, avg_fitness, current_best))
        
        print(f'Generación {gen+1}: Mejor fitness = {current_best}, Promedio = {avg_fitness:.2f}')
        
        # Crear nueva población
        new_pop = []
        
        # Elitismo: mantener los 2 mejores
        elite_indices = np.argsort(fitness)[:2]
        for idx in elite_indices:
            new_pop.append(pop[idx].copy())
        
        # Generar descendencia
        while len(new_pop) < POP_SIZE:
            p1, p2 = tournament_selection(pop, fitness)
            
            if rd.random() < CROSS_RATE:
                child1, child2 = ordered_crossover(p1, p2)
            else:
                child1, child2 = p1.copy(), p2.copy()
            
            if mutation == 'on':
                child1 = swap_mutation(child1)
                child2 = swap_mutation(child2)
            
            new_pop.extend([child1, child2])
        
        pop = new_pop[:POP_SIZE]  # Asegurar tamaño correcto
    
    # Mostrar resultados finales
    print(f"\nMejor solución encontrada: {best_fitness} contenedores")
    
    # Mostrar la distribución en contenedores
    containers = []
    current_rows = [[],[],[]]
    row_lengths = [0,0,0]
    
    for box in best_individual:
        placed = False
        # Intentar colocar en la fila actual
        for i in sorted(range(3), key = lambda x: row_lengths[x]):
            if row_lengths[i]+box <= CONT_LENGTH:
                current_rows[i].append(box)
                row_lengths[i] += box
                placed = True
                break

        if not placed:
            containers.append(current_rows)
            
            current_rows = [[],[],[]]
            row_lengths = [0,0,0]

            current_rows[0].append(box)
            row_lengths[0] += box
    
    if any(row for row in current_rows):
        containers.append(current_rows)
    
    # Calcular eficiencia
    for i, cont in enumerate(containers, 1):
        total_length = len(cont)

        current_rows = [[],[],[]]
        row_lengths = [0,0,0]
        for row in cont:
            for box in row:
                for j in range(3):
                    if row_lengths[j] + box <= CONT_LENGTH:
                        current_rows[j].append(box)
                        row_lengths[j] += box
                        break
            rows = sum(1 for row in current_rows if row)
            efficiency = total_length / (CONT_LENGTH * rows * BOX_WIDTH)
            print(f'Contenedor {i}: {current_rows} (Total: {total_length}m, Eficiencia: {efficiency:.2%})')
    
    return best_individual, best_fitness, fitness_history, containers

# Ejecutar el algoritmo
best_sol, best_fitness, history, containers = AG(mutation='off')
print(f"Número mínimo de contenedores necesarios: {best_fitness}")
plot_fitness(history)
visualize_containers(containers)
