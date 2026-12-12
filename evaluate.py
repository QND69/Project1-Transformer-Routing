import time
import numpy as np
import torch
from model import AttentionModel
from baselines import solve_tsp_nn, solve_tsp_ortools, solve_cvrp_nn, solve_cvrp_ortools


def run_benchmark(problem, num_nodes, num_samples=100, seed=42):
    rng = np.random.default_rng(seed)
    model = AttentionModel(problem=problem)
    weight_path = f"weights/{problem}{num_nodes}.pt"
    model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    model.eval()

    nn_costs, nn_times = [], []
    or_costs, or_times = [], []
    tf_greedy_costs, tf_greedy_times = [], []
    tf_samp_costs, tf_samp_times = [], []

    cap = 30.0 if num_nodes <= 20 else 40.0

    for _ in range(num_samples):
        coords = rng.random((num_nodes, 2)).astype(np.float32)
        if problem == "tsp":
            _, c_nn, t_nn = solve_tsp_nn(coords)
            _, c_or, t_or = solve_tsp_ortools(coords)
            data = {"coords": torch.tensor(coords).unsqueeze(0)}
        else:
            depot = rng.random((1, 2)).astype(np.float32)
            demand = (rng.integers(1, 10, size=(num_nodes,)) / cap).astype(np.float32)
            _, c_nn, t_nn = solve_cvrp_nn(depot, coords, demand)
            _, c_or, t_or = solve_cvrp_ortools(depot, coords, demand)
            data = {
                "depot": torch.tensor(depot).unsqueeze(0),
                "coords": torch.tensor(coords).unsqueeze(0),
                "demand": torch.tensor(demand).unsqueeze(0),
            }

        nn_costs.append(c_nn); nn_times.append(t_nn)
        or_costs.append(c_or); or_times.append(t_or)

        # Transformer Greedy
        t0 = time.perf_counter()
        with torch.no_grad():
            c_g, _, _ = model(data, greedy=True)
        tf_greedy_costs.append(c_g.item())
        tf_greedy_times.append(time.perf_counter() - t0)

        # Transformer Sampling (B=64)
        t0 = time.perf_counter()
        batch_data = {k: v.repeat(64, *([1] * (v.ndim - 1))) for k, v in data.items()}
        with torch.no_grad():
            c_s, _, _ = model(batch_data, greedy=False)
        tf_samp_costs.append(c_s.min().item())
        tf_samp_times.append(time.perf_counter() - t0)

    base = np.mean(or_costs)
    print(f"\n### Kết quả thực nghiệm {problem.upper()}-{num_nodes} (trung bình trên {num_samples} bản đồ)")
    print("| Phương pháp | Độ dài TB | Gap vs OR-Tools | Thời gian TB/bản đồ |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| Nearest Neighbor | {np.mean(nn_costs):.4f} | +{(np.mean(nn_costs)-base)/base*100:.2f}% | {np.mean(nn_times)*1000:.2f} ms |")
    print(f"| Google OR-Tools | {base:.4f} | 0.00% | {np.mean(or_times)*1000:.2f} ms |")
    print(f"| Transformer (Greedy) | {np.mean(tf_greedy_costs):.4f} | +{(np.mean(tf_greedy_costs)-base)/base*100:.2f}% | {np.mean(tf_greedy_times)*1000:.2f} ms |")
    print(f"| Transformer (Sampling 64) | {np.mean(tf_samp_costs):.4f} | +{(np.mean(tf_samp_costs)-base)/base*100:.2f}% | {np.mean(tf_samp_times)*1000:.2f} ms |")


if __name__ == "__main__":
    for prob, n in [("tsp", 20), ("tsp", 50), ("cvrp", 20), ("cvrp", 50)]:
        run_benchmark(prob, n, num_samples=100)