from docplex.mp.model import Model

from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.translators import from_docplex_mp
from qiskit_optimization.utils import algorithm_globals
from qiskit_optimization.minimum_eigensolvers import QAOA
from qiskit_optimization.optimizers import SPSA

from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2

# Generar un grafo de 4 nodos
n = 4
edges = [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (1, 2, 1.0), (2, 3, 1.0)]  # (nodo_i, nodo_j, peso)

# Formular el problema como un modelo Docplex
model = Model()

# Crear n variables binarias
x = model.binary_var_list(n)

# Definir la función objetivo a maximizar
model.maximize(model.sum(w * x[i] * (1 - x[j]) + w * (1 - x[i]) * x[j] for i, j, w in edges))

# Fijar el nodo 0 en 1 para romper la simetría de la solución max-cut
model.add(x[0] == 1)

# Convertir el modelo Docplex en un objeto QuadraticProgram
problem = from_docplex_mp(model)

# Ejecutar el algoritmo cuántico QAOA en el simulador
seed = 1234
algorithm_globals.random_seed = seed

spsa = SPSA(maxiter=250)
sampler = SamplerV2(seed=seed, default_shots=10000)
pass_manager = generate_preset_pass_manager(optimization_level=1, backend=AerSimulator())
qaoa = QAOA(sampler=sampler, optimizer=spsa, reps=5, pass_manager=pass_manager)
algorithm = MinimumEigenOptimizer(qaoa)
result = algorithm.solve(problem)
print(result.prettyprint())  # Imprime la solución, x=[1, 0, 1, 0], el costo fval=4