"""
TSP con tres metaheurísticas sencillas:
- Recocido Simulado (Simulated Annealing)
- Búsqueda Tabú (Tabu Search)
- Colonia de Hormigas (ACO)

Puntos:
(0,0), (1,5), (4,2), (6,6), (8,3), (3,7), (7,1)
"""

import math
import random
import time

# 1. Datos

points = [
    (0, 0),
    (1, 5),
    (4, 2),
    (6, 6),
    (8, 3),
    (3, 7),
    (7, 1),
]

N = len(points)


def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


# Precomputamos la matriz de distancias
dist_matrix = [[0.0] * N for _ in range(N)]
for i in range(N):
    for j in range(N):
        if i != j:
            dist_matrix[i][j] = euclidean(points[i], points[j])


# 2. Funciones auxiliares

def route_length(route):
    """Longitud total de una ruta cerrada (vuelta al origen)."""
    total = 0.0
    for i in range(len(route)):
        j = (i + 1) % len(route)
        total += dist_matrix[route[i]][route[j]]
    return total


def random_route():
    """Ruta aleatoria que empieza en 0 y permuta el resto."""
    nodes = list(range(N))
    start = nodes[0]
    rest = nodes[1:]
    random.shuffle(rest)
    return [start] + rest


def two_opt_swap(route, i, k):
    """Devuelve una ruta con el segmento [i:k] invertido (operador 2-opt)."""
    new_route = route[:i] + route[i:k + 1][::-1] + route[k + 1:]
    return new_route


# 3. Recocido Simulado

def simulated_annealing(max_iter=10000, T_start=10.0, T_end=1e-3, alpha=0.999):
    current = random_route()
    current_cost = route_length(current)
    best = current[:]
    best_cost = current_cost

    T = T_start
    it = 0

    while T > T_end and it < max_iter:
        # Generamos vecino con 2-opt
        i, k = sorted(random.sample(range(1, N), 2))  # no tocamos el 0
        neighbor = two_opt_swap(current, i, k)
        neighbor_cost = route_length(neighbor)

        delta = neighbor_cost - current_cost
        if delta < 0 or random.random() < math.exp(-delta / T):
            current = neighbor
            current_cost = neighbor_cost
            if current_cost < best_cost:
                best = current
                best_cost = current_cost

        T *= alpha
        it += 1

    return best, best_cost


# 4. Búsqueda Tabú

def tabu_search(max_iter=500, tabu_tenure=15, neighborhood_size=50):
    # Ruta inicial (aleatoria)
    current = random_route()
    current_cost = route_length(current)
    best = current[:]
    best_cost = current_cost

    # Tabú: guardamos pares (i, j) de intercambios en ruta
    tabu_list = {}
    iteration = 0

    while iteration < max_iter:
        iteration += 1
        best_candidate = None
        best_candidate_cost = float("inf")
        best_move = None

        for _ in range(neighborhood_size):
            i, j = sorted(random.sample(range(1, N), 2))  # no intercambiamos el nodo 0
            move = (i, j)
            candidate = current[:]
            candidate[i], candidate[j] = candidate[j], candidate[i]
            candidate_cost = route_length(candidate)

            if move not in tabu_list or candidate_cost < best_cost:
                if candidate_cost < best_candidate_cost:
                    best_candidate = candidate
                    best_candidate_cost = candidate_cost
                    best_move = move

        if best_candidate is None:
            break

        # Actualizar solución actual
        current = best_candidate
        current_cost = best_candidate_cost

        # Actualizar lista tabú
        # Reducimos tenures existentes
        for m in list(tabu_list.keys()):
            tabu_list[m] -= 1
            if tabu_list[m] <= 0:
                del tabu_list[m]

        # Añadimos nuevo movimiento como tabú
        if best_move is not None:
            tabu_list[best_move] = tabu_tenure

        # Actualizamos mejor global
        if current_cost < best_cost:
            best = current[:]
            best_cost = current_cost

    return best, best_cost


# 5. Colonia de Hormigas (ACO sencillo)

def ant_colony_optimization(
    n_ants=20,
    n_iterations=150,
    alpha=1.0,
    beta=5.0,
    rho=0.5,
    Q=100.0,
):
    # Inicialización de feromonas
    tau = [[1.0 for _ in range(N)] for _ in range(N)]
    # Heurística: 1/distancia
    eta = [[0.0 for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if i != j:
                eta[i][j] = 1.0 / (dist_matrix[i][j] + 1e-9)

    best_route = None
    best_cost = float("inf")

    for _ in range(n_iterations):
        all_routes = []
        all_costs = []

        for _ in range(n_ants):
            # Cada hormiga construye un tour empezando en 0
            start = 0
            route = [start]
            unvisited = set(range(N))
            unvisited.remove(start)

            current = start
            while unvisited:
                probabilities = []
                nodes = list(unvisited)
                denom = 0.0
                for j in nodes:
                    denom += (tau[current][j] ** alpha) * (eta[current][j] ** beta)

                for j in nodes:
                    prob = (tau[current][j] ** alpha) * (eta[current][j] ** beta) / (denom + 1e-12)
                    probabilities.append(prob)

                # Ruleta
                r = random.random()
                cumulative = 0.0
                for idx, j in enumerate(nodes):
                    cumulative += probabilities[idx]
                    if r <= cumulative:
                        next_node = j
                        break
                else:
                    next_node = nodes[-1]

                route.append(next_node)
                unvisited.remove(next_node)
                current = next_node

            cost = route_length(route)
            all_routes.append(route)
            all_costs.append(cost)

            if cost < best_cost:
                best_cost = cost
                best_route = route

        # Actualización de feromonas
        # Evaporación
        for i in range(N):
            for j in range(N):
                tau[i][j] *= (1 - rho)
                if tau[i][j] < 1e-9:
                    tau[i][j] = 1e-9

        # Depósito por cada hormiga
        for route, cost in zip(all_routes, all_costs):
            deposit = Q / cost
            for i in range(len(route)):
                a = route[i]
                b = route[(i + 1) % len(route)]
                tau[a][b] += deposit
                tau[b][a] += deposit

    return best_route, best_cost


# 6. Ejecución y comparación

def pretty_route(route):
    return " -> ".join(str(i) for i in route) + " -> " + str(route[0])


def main():
    random.seed(42)

    results = {}

    # Recocido Simulado
    t0 = time.time()
    sa_route, sa_cost = simulated_annealing()
    t1 = time.time()
    results["SA"] = {
        "route": sa_route,
        "cost": sa_cost,
        "time": t1 - t0,
    }

    # Búsqueda Tabú
    t0 = time.time()
    tabu_route, tabu_cost = tabu_search()
    t1 = time.time()
    results["Tabu"] = {
        "route": tabu_route,
        "cost": tabu_cost,
        "time": t1 - t0,
    }

    # Colonia de Hormigas
    t0 = time.time()
    aco_route, aco_cost = ant_colony_optimization()
    t1 = time.time()
    results["ACO"] = {
        "route": aco_route,
        "cost": aco_cost,
        "time": t1 - t0,
    }

    # Mejor solución encontrada entre las tres metaheurísticas
    best_cost_overall = min(r["cost"] for r in results.values())

    print("PUNTOS (índice -> coordenadas):")
    for i, p in enumerate(points):
        print(f"{i}: {p}")
    print("\nRESULTADOS:\n")

    for name, res in results.items():
        rel_gap = (res["cost"] - best_cost_overall) / best_cost_overall * 100.0
        print(f"== {name} ==")
        print(f"Ruta: {pretty_route(res['route'])}")
        print(f"Distancia total: {res['cost']:.4f}")
        print(f"Tiempo (s): {res['time']:.6f}")
        print(f"Calidad respecto a la mejor: {rel_gap:.2f}% por encima de la mejor encontrada")
        print()

    # Breve reflexión final (máx 5 líneas)
    print("Reflexión final:")
    print(
        "En este ejemplo, las tres metaheurísticas encuentran rutas bastante buenas,\n"
        "aunque ninguna asegura encontrar la mejor posible. El recocido simulado prueba muchas opciones\n"
        "distintas al principio pero depende mucho de cómo se ajuste la temperatura. La búsqueda\n"
        "tabú mejora la solución de forma más local y evita volver a lo mismo gracias a su memoria tabú. La\n"
        "colonia de hormigas aprovecha bien las rutas que van saliendo buenas por las feromonas, pero necesita\n"
        "más parámetros y suele tardar más en calcular."
    )


if __name__ == "__main__":
    main()
