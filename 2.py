# 2_fixed_pulp.py
# Fallback a pulp/CBC si no hay CPLEX. Dibuja rutas al final.
import random
import math
import matplotlib.pyplot as plt

from docplex.mp.model import Model
from docplex.mp.utils import DOcplexException

# pulp para fallback clásico open-source (CBC)
import pulp

random.seed(42)

# ------------------------
# Datos (ajusta a tu caso)
# ------------------------
n_customers = 6   # número de clientes (puedes reemplazarlo por tus coords)
K = 2             # vehículos
depot = (0.0, 0.0)

# generar clientes aleatorios (reemplaza por tus coordenadas si querés)
customers = [(random.uniform(-5, 5), random.uniform(-5, 5)) for _ in range(n_customers)]
locations = [depot] + customers
n_nodes = len(locations)

def euclid(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

dist_matrix = [[euclid(locations[i], locations[j]) for j in range(n_nodes)] for i in range(n_nodes)]

# ------------------------
# Construir modelo DOcplex (MTZ-like)
# ------------------------
model = Model(name='vrp_simple')

x = {}
for i in range(n_nodes):
    for j in range(n_nodes):
        if i != j:
            x[i, j] = model.binary_var(name=f"x_{i}_{j}")

# variables continuas u (MTZ)
u = {}
Q = n_customers + 1
for i in range(1, n_nodes):
    u[i] = model.continuous_var(lb=1, ub=Q, name=f"u_{i}")

model.minimize(model.sum(dist_matrix[i][j] * x[i, j] for i, j in x))

for i in range(1, n_nodes):
    model.add_constraint(model.sum(x[i, j] for j in range(n_nodes) if j != i) == 1)
    model.add_constraint(model.sum(x[j, i] for j in range(n_nodes) if j != i) == 1)

model.add_constraint(model.sum(x[0, j] for j in range(1, n_nodes)) == K)
model.add_constraint(model.sum(x[j, 0] for j in range(1, n_nodes)) == K)

for i in range(1, n_nodes):
    for j in range(1, n_nodes):
        if i != j:
            model.add_constraint(u[i] - u[j] + Q * x[i, j] <= Q - 1)

# ------------------------
# Intento CPLEX via DOcplex; si falla -> fallback a pulp (CBC)
# ------------------------
solution = {}  # (i,j)->0/1
use_docplex_solution = False

try:
    print("Intentando resolver con DOcplex (CPLEX) usando model.solve() ...")
    res = model.solve()
    if res is None:
        raise DOcplexException("DOcplex returned no solution object.")
    print("Solución DOcplex encontrada — extrayendo variables.")
    for (i, j), var in x.items():
        val = int(round(res.get_value(var)))
        solution[(i, j)] = val
    use_docplex_solution = True
except DOcplexException as e:
    print("No hay CPLEX/DOcplex disponible. Haciendo fallback a solver clásico (pulp + CBC).")
    print("Error:", e)

    # Construir modelo equivalente en pulp (MIP)
    prob = pulp.LpProblem("vrp_pulp", pulp.LpMinimize)

    # Variables pulp
    pulp_x = {}
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j:
                pulp_x[i, j] = pulp.LpVariable(f"x_{i}_{j}", cat="Binary")

    pulp_u = {}
    for i in range(1, n_nodes):
        pulp_u[i] = pulp.LpVariable(f"u_{i}", lowBound=1, upBound=Q, cat="Continuous")

    # Objetivo
    prob += pulp.lpSum(dist_matrix[i][j] * pulp_x[i, j] for i, j in pulp_x)

    # Restricciones
    for i in range(1, n_nodes):
        prob += pulp.lpSum(pulp_x[i, j] for j in range(n_nodes) if j != i) == 1
        prob += pulp.lpSum(pulp_x[j, i] for j in range(n_nodes) if j != i) == 1

    prob += pulp.lpSum(pulp_x[0, j] for j in range(1, n_nodes)) == K
    prob += pulp.lpSum(pulp_x[j, 0] for j in range(1, n_nodes)) == K

    for i in range(1, n_nodes):
        for j in range(1, n_nodes):
            if i != j:
                prob += pulp_u[i] - pulp_u[j] + Q * pulp_x[i, j] <= Q - 1

    # Solver CBC (viene con pulp). Mensaje activable con msg=True
    solver = pulp.PULP_CBC_CMD(msg=False)
    print("Resolviendo con pulp (CBC)...")
    prob.solve(solver)

    status = pulp.LpStatus[prob.status]
    print("Estado pulp:", status)

    # Extraer solución
    for (i, j), var in pulp_x.items():
        val = int(pulp.value(var))
        solution[(i, j)] = val

# ------------------------
# Reconstruir rutas
# ------------------------
def extract_routes(solution_x, K, n_nodes):
    succ = {i: None for i in range(n_nodes)}
    for (i, j), val in solution_x.items():
        if val == 1:
            succ[i] = j

    routes = []
    for _ in range(K):
        route = [0]
        cur = 0
        visited_local = set([0])
        while True:
            nxt = succ.get(cur)
            if nxt is None:
                break
            route.append(nxt)
            if nxt == 0:
                break
            if nxt in visited_local:
                break
            visited_local.add(nxt)
            cur = nxt
        routes.append(route)
    return routes

routes = extract_routes(solution, K, n_nodes)

# ------------------------
# Plot: dibujar depósito, clientes y rutas
# ------------------------
def plot_routes(locations, routes, title="Rutas VRP (resultado)"):
    depot = locations[0]
    customers = locations[1:]
    fig, ax = plt.subplots(figsize=(8, 6))

    xs = [p[0] for p in customers]
    ys = [p[1] for p in customers]
    ax.scatter(xs, ys, marker='o', s=80, label='Clientes')
    for i, (xpt, ypt) in enumerate(customers, start=1):
        ax.text(xpt + 0.08, ypt + 0.08, str(i), fontsize=9)

    ax.scatter([depot[0]], [depot[1]], marker='s', s=140, c='red', label='Depósito (0)')
    ax.text(depot[0] + 0.08, depot[1] + 0.08, '0 (Depósito)', fontsize=10, fontweight='bold')

    colors = ['tab:blue', 'tab:green', 'tab:orange', 'tab:purple', 'tab:brown']
    for k, route in enumerate(routes):
        color = colors[k % len(colors)]
        route_points = [locations[node] for node in route]
        xs = [p[0] for p in route_points]
        ys = [p[1] for p in route_points]
        ax.plot(xs, ys, linestyle='-', linewidth=2, marker='o', label=f'Vehículo {k+1}', color=color)
        for i in range(len(route_points)-1):
            x0, y0 = route_points[i]
            x1, y1 = route_points[i+1]
            ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle='->', lw=1.5, color=color, shrinkA=5, shrinkB=5))

    source = "CPLEX" if use_docplex_solution else "pulp(CBC)"
    ax.set_title(f"{title}  ({source})")
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    outname = 'vrp_routes.png'
    plt.savefig(outname, dpi=150)
    print(f"Gráfico guardado en: {outname}")
    plt.show()

print("Rutas extraídas:", routes)
plot_routes(locations, routes, title="Rutas resultantes (VRP)")

# ------------------------
# Imprimir coste total
total_cost = sum(dist_matrix[i][j] for (i, j), val in solution.items() if val == 1)
print(f"Costo total (distancia) de la solución: {total_cost:.4f}")
