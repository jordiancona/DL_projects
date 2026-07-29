
import numpy as np
import random as rd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-et', '--elitism', help = 'Decide if elitism is used or not.')
parser.add_argument('-mu', '--mutation', help = 'Decide if mutation is used or not.')
parser.add_argument('-sl', '--selection', help = 'Set the selectino method.')
parser.add_argument('-cr', '--crossover', help = 'Set the crossover method.')
args = parser.parse_args()

'''
run as: python ag_ackley -et "on/off" -mu "on/off" -sl "selection" -cr "selection"
'''

# general parameters
POP_SIZE =  500
N_GENS = 2
N_GEN = 100
BOUNDS = (-30,30)
NO_IMPROV_LIMIT = 10
BITS = 16
MUTATION_RATE = 0.01

def Ackley(x1, x2, a = 20, b = 0.2, c = 2*np.pi):
    d = 2
    sum_sq = x1**2 + x2**2
    sum_cos = np.cos(c*x1) + np.cos(c*x2)
    term1 = -a*np.exp(-b*np.sqrt(sum_sq/d))
    term2 = -np.exp(sum_cos/d)
    return a + np.exp(1) + term1 + term2

def fitness(ind):
    x1, x2 = bin_to_real(ind[:BITS]), bin_to_real(ind[BITS:])
    return Ackley(x1, x2)

# decoding and encoding functions
def real_to_bin(x):
    scale = (x - BOUNDS[0]) / (BOUNDS[1] - BOUNDS[0])
    int_val = int(scale * (2*BITS - 1))
    return format(int_val, f'0{BITS}b')

def bin_to_real(binary):
    int_val = int(''.join(map(str, binary)), 2)
    scale = int_val / (2**len(binary) - 1)
    return BOUNDS[0] + scale*(BOUNDS[1] - BOUNDS[0])

# set population
def set_population():
    return [np.random.randint(0,2,N_GENS*BITS) for _ in range(POP_SIZE)]

# selection functions
def tournament_selection(pop, fitness, k = 3):
    selected = rd.sample(list(zip(pop, fitness)),k)
    return min(selected, key = lambda x: x[1])[0]

def roulette_selection(pop, fitness):
    inv_fitness = [1/(f + 1e-6) for f in fitness]
    total = sum(inv_fitness)
    probs = [f/total for f in inv_fitness]
    return pop[np.random.choice(len(pop), p = probs)]

# crossover functions
def crossover_one_point(p1, p2):
    point = rd.randint(1, len(p1) - 1)
    child = np.concatenate([p1[:point], p2[point:]])
    return child

def crossover_two_points(p1, p2):
    point1 = rd.randint(1, len(p1)-2)
    point2 = rd.randint(point1 + 1, len(p1)-1)
    child = np.concatenate([p1[:point1],p2[point1:point2],p1[point2:]])
    return child

def crossover_uniform(p1, p2):
    mask = np.random.randint(0,2,len(p1))
    return np.where(mask, p1, p2)

# mutation 
def mutation_swap(ind):
    for i in range(len(ind)):
        if rd.random() < MUTATION_RATE:
            ind[i] = 1 - ind[i]
    return ind

# AG 
def AG_Acklen(elitism = 'on', mutation = 'on', selection = 'tournament', crossover = 'one_point'):
    pop = set_population()
    history = []
    avg_fitness = []
    best_fit_gen = []
    best_fitness = float('inf')
    best_ind = None
    stagnation_count = 0

    for gen in range(N_GEN):
        fitnesses = [fitness(ind) for ind in pop]
        history.append(np.array([[bin_to_real(ind[:BITS]), bin_to_real(ind[BITS:]), fitness(ind)] for ind in pop]))

        if elitism == 'on':
            elite_idx = np.argmin(fitnesses)
            elite = pop[elite_idx]

        new_pop = []
        while len(new_pop) < POP_SIZE:
            match selection:
                case 'tournament':
                    parent1 = tournament_selection(pop, fitnesses)
                    parent2 = tournament_selection(pop, fitnesses)
                case 'roulette':
                    parent1 = roulette_selection(pop, fitnesses)
                    parent2 = roulette_selection(pop, fitnesses)
            
            match crossover:
                case 'one_point':
                    child = crossover_one_point(parent1, parent2)
                
                case 'two_point':
                    child = crossover_two_points(parent1, parent2)
                
                case 'uniform':
                    child = crossover_uniform(parent1, parent2)
            
            if mutation == 'on':
                if stagnation_count >= NO_IMPROV_LIMIT:
                    child = mutation_swap(child)
            
            new_pop.append(child)

        if elitism == 'on':
            new_fitness = [fitness(ind) for ind in new_pop]
            worst_idx = np.argmax(new_fitness)
            new_pop[worst_idx] = elite
        
        pop = new_pop
        best_gen_fitness = min(fitnesses)
        if best_gen_fitness < best_fitness:
            best_fitness = best_gen_fitness
            best_ind = pop[np.argmin(fitnesses)]
            stagnation_count = 0
        else:
            stagnation_count +=1
        
        #print(f'Gen {gen+1}: best fitness = {best_fitness:.6f}')
        avg_fitness.append(np.mean(fitnesses))
        best_fit_gen.append(best_fitness)
    
    print(f'\n Mejor individuo: {best_ind} - Fitness: {best_fitness:.4f}')
    x1, x2 = bin_to_real(best_ind[:BITS]), bin_to_real(best_ind[BITS:])
    print(f'Mejor soución (x1, x2): ({x1:.4f}, {x2:.4f}) - Fitness: {best_fitness}')
    return history, best_fit_gen, avg_fitness

# functions for plotting results
def animate_evolution(history):
    for frame in range(len(history)):
        data = history[frame]
        plt.xlim(BOUNDS)
        plt.ylim(BOUNDS)
        plt.title("Evolución de la población GA")
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.plot(0, 0, 'r+', markersize = 12, label = 'Mínimo global (0,0)')
        plt.scatter(data[:,0], data[:,1], s = 20, c = 'blue')
        if frame in [0,10,20,30,40,50,60,70,80,90,99]:
            plt.savefig(f'population_in_gen_{frame}.png')
            plt.close()

def animate_3d(history):
    for frame in range(len(history)):
        fig = plt.figure()
        data = history[frame]
        ax = fig.add_subplot(111, projection='3d')
        ax.set_xlim(BOUNDS)
        ax.set_ylim(BOUNDS)
        ax.set_zlim(0, 25)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_zlabel("f(x1, x2)")

        # Ackley surface
        X = np.linspace(*BOUNDS, 600)
        Y = np.linspace(*BOUNDS, 600)
        X, Y = np.meshgrid(X, Y)
        Z = Ackley(X, Y)
        ax.plot_surface(X, Y, Z, cmap = 'viridis', alpha = 0.6, edgecolor = 'none')

        # Initialize population
        ax.scatter(data[:,0], data[:,1], data[:,2], c = 'red', s = 10)
        if frame in [0,10,20,30,40,50,60,70,80,90,99]:
            plt.savefig(f'population_in_gen_{frame}_3D.png')
            plt.cla()

def plot_performance(best_fitness, avg_fitness):
    plt.figure(figsize = (10,5))
    plt.plot(best_fitness, label = 'best fitness', c = 'b', lw = 0.8)
    plt.plot(avg_fitness, label = 'average fitness', c = 'r', lw = 0.8)
    plt.title('Fitness evolution')
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('fitness_evolution.png')

# set the variables
elitism = args.elitism
mut = args.mutation
selection = args.selection
crossover = args.crossover

# run de algorithm and plot
history, best_fitness, avg_fitness = AG_Acklen(elitism = elitism, mutation = mut, selection = selection, crossover = crossover)
animate_evolution(history)
animate_3d(history)
plot_performance(best_fitness, avg_fitness)

