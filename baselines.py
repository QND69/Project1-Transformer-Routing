import time
import numpy as np
from ortools.constraint_solver import routing_enums_pb2, pywrapcp

SCALE = 100000  # OR-Tools yêu cầu ma trận khoảng cách kiểu số nguyên


def compute_tsp_length(coords, tour):
    ordered = coords[tour]
    rolled = np.roll(ordered, -1, axis=0)
    return float(np.linalg.norm(ordered - rolled, axis=-1).sum())


def compute_cvrp_length(depot, coords, tour):
    all_pts = np.vstack([depot, coords])
    pts = all_pts[tour]
    return float(np.linalg.norm(pts[1:] - pts[:-1], axis=-1).sum())


def solve_tsp_nn(coords):
    t0 = time.perf_counter()
    n = len(coords)
    visited = [False] * n
    tour = [0]
    visited[0] = True
    for _ in range(n - 1):
        curr = tour[-1]
        dists = np.linalg.norm(coords - coords[curr], axis=-1)
        dists[visited] = np.inf
        nxt = int(np.argmin(dists))
        visited[nxt] = True
        tour.append(nxt)
    elapsed = time.perf_counter() - t0
    return tour, compute_tsp_length(coords, tour), elapsed


def solve_tsp_ortools(coords):
    t0 = time.perf_counter()
    n = len(coords)
    dist_matrix = (np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1) * SCALE).astype(int)

    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        return int(dist_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)])

    transit_cb_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_params.time_limit.FromMilliseconds(50)

    solution = routing.SolveWithParameters(search_params)
    tour = []
    index = routing.Start(0)
    while not routing.IsEnd(index):
        tour.append(manager.IndexToNode(index))
        index = solution.Value(routing.NextVar(index))

    elapsed = time.perf_counter() - t0
    return tour, compute_tsp_length(coords, tour), elapsed


def solve_cvrp_nn(depot, coords, demand_norm):
    t0 = time.perf_counter()
    n = len(coords)
    all_pts = np.vstack([depot, coords])
    visited = [False] * (n + 1)
    visited[0] = True
    tour = [0]
    rem_cap = 1.0

    while not all(visited[1:]):
        curr = tour[-1]
        best_next = 0
        best_dist = np.inf
        for j in range(1, n + 1):
            if not visited[j] and demand_norm[j - 1] <= rem_cap + 1e-6:
                d = np.linalg.norm(all_pts[j] - all_pts[curr])
                if d < best_dist:
                    best_dist = d
                    best_next = j
        if best_next == 0:
            tour.append(0)
            rem_cap = 1.0
        else:
            tour.append(best_next)
            visited[best_next] = True
            rem_cap -= demand_norm[best_next - 1]

    if tour[-1] != 0:
        tour.append(0)
    elapsed = time.perf_counter() - t0
    return tour, compute_cvrp_length(depot, coords, tour), elapsed


def solve_cvrp_ortools(depot, coords, demand_norm):
    t0 = time.perf_counter()
    all_pts = np.vstack([depot, coords])
    m = len(all_pts)
    dist_matrix = (np.linalg.norm(all_pts[:, None, :] - all_pts[None, :, :], axis=-1) * SCALE).astype(int)

    cap_int = 1000
    demands_int = [0] + [int(round(d * cap_int)) for d in demand_norm]
    num_vehicles = m - 1

    manager = pywrapcp.RoutingIndexManager(m, num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        return int(dist_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)])

    transit_cb_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    def demand_callback(from_index):
        return demands_int[manager.IndexToNode(from_index)]

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(demand_cb_idx, 0, [cap_int] * num_vehicles, True, "Capacity")

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_params.time_limit.FromMilliseconds(100)

    solution = routing.SolveWithParameters(search_params)
    tour = [0]
    for v in range(num_vehicles):
        index = routing.Start(v)
        route = []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            if node != 0:
                route.append(node)
            index = solution.Value(routing.NextVar(index))
        if route:
            tour.extend(route)
            tour.append(0)

    elapsed = time.perf_counter() - t0
    return tour, compute_cvrp_length(depot, coords, tour), elapsed