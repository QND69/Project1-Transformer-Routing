import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
import streamlit as st
from model import AttentionModel
from baselines import solve_tsp_ortools, solve_cvrp_ortools

st.set_page_config(page_title="Demo Transformer TSP & CVRP", layout="wide")
st.title("Trực quan hóa Tối ưu hóa Lộ trình (TSP & CVRP) bằng Transformer")
st.caption("Project 1 - Sinh viên: Nguyễn Đức Quang (202416327) | GVHD: TS. Đỗ Tuấn Anh")


@st.cache_resource
def load_model(problem, num_nodes):
    weight_path = f"weights/{problem}{num_nodes}.pt"
    if not os.path.exists(weight_path):
        return None
    model = AttentionModel(problem=problem)
    model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def plot_tsp(ax, coords, tour, title):
    ordered = coords[tour]
    closed = np.vstack([ordered, ordered[0]])
    ax.plot(closed[:, 0], closed[:, 1], "-o", color="#2563eb", linewidth=1.8, markersize=6)
    ax.scatter(coords[tour[0], 0], coords[tour[0], 1], color="#dc2626", s=120, zorder=5, label="Điểm xuất phát")
    for idx, (x, y) in enumerate(coords):
        ax.text(x + 0.012, y + 0.012, str(idx), fontsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")


def plot_cvrp(ax, depot, coords, demand_raw, cap, tour, title):
    all_pts = np.vstack([depot, coords])
    # Tách tour thành các chuyến xe (sub-routes) ngăn bởi depot (0)
    routes = []
    curr = []
    for node in tour:
        if node == 0:
            if curr:
                routes.append([0] + curr + [0])
                curr = []
        else:
            curr.append(node)

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(routes), 1)))
    for r_idx, r in enumerate(routes):
        pts = all_pts[r]
        load = sum(demand_raw[n - 1] for n in r if n != 0)
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=colors[r_idx], linewidth=1.8, markersize=5,
                label=f"Chuyến {r_idx + 1} (Tải: {load}/{int(cap)})")

    ax.scatter(depot[0, 0], depot[0, 1], color="#dc2626", marker="s", s=150, zorder=6, label="Kho (Depot)")
    for i, (x, y) in enumerate(coords):
        ax.text(x + 0.012, y + 0.012, f"{i+1}(d={demand_raw[i]})", fontsize=7.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)


# Thanh điều khiển bên trái
with st.sidebar:
    st.header("Cấu hình bài toán")
    problem = st.selectbox("Loại bài toán", ["tsp", "cvrp"], format_func=lambda x: x.upper())
    num_nodes = st.selectbox("Số lượng điểm khách hàng (N)", [20, 50])
    decode_mode = st.radio("Chế độ giải mã Transformer", ["Greedy (Tham lam)", "Sampling (B = 64)"])
    seed = st.number_input("Random Seed (đổi bản đồ)", min_value=0, max_value=9999, value=42, step=1)

model = load_model(problem, num_nodes)
if model is None:
    st.error(f"Chưa tìm thấy file trọng số `weights/{problem}{num_nodes}.pt`. Hãy tải file từ Google Colab bỏ vào thư mục `weights/`.")
    st.stop()

rng = np.random.default_rng(int(seed))
coords = rng.random((num_nodes, 2)).astype(np.float32)

if problem == "tsp":
    or_tour, or_cost, or_time = solve_tsp_ortools(coords)
    data = {"coords": torch.tensor(coords).unsqueeze(0)}
else:
    cap = 30.0 if num_nodes <= 20 else 40.0
    depot = rng.random((1, 2)).astype(np.float32)
    demand_raw = rng.integers(1, 10, size=(num_nodes,))
    demand_norm = (demand_raw / cap).astype(np.float32)
    or_tour, or_cost, or_time = solve_cvrp_ortools(depot, coords, demand_norm)
    data = {
        "depot": torch.tensor(depot).unsqueeze(0),
        "coords": torch.tensor(coords).unsqueeze(0),
        "demand": torch.tensor(demand_norm).unsqueeze(0),
    }

t0 = time.perf_counter()
with torch.no_grad():
    if "Greedy" in decode_mode:
        tf_cost, _, tf_tours = model(data, greedy=True)
        best_cost = tf_cost.item()
        best_tour = tf_tours[0].numpy().tolist()
    else:
        batch_data = {k: v.repeat(64, *([1] * (v.ndim - 1))) for k, v in data.items()}
        tf_cost, _, tf_tours = model(batch_data, greedy=False)
        best_idx = int(tf_cost.argmin().item())
        best_cost = tf_cost[best_idx].item()
        best_tour = tf_tours[best_idx].numpy().tolist()
tf_time = time.perf_counter() - t0

gap = (best_cost - or_cost) / or_cost * 100.0

col1, col2 = st.columns(2)
with col1:
    st.metric("Google OR-Tools (Độ dài)", f"{or_cost:.4f}", f"Thời gian: {or_time*1000:.2f} ms")
    fig1, ax1 = plt.subplots(figsize=(6, 5.5))
    if problem == "tsp":
        plot_tsp(ax1, coords, or_tour, "Lộ trình Google OR-Tools")
    else:
        plot_cvrp(ax1, depot, coords, demand_raw, cap, or_tour, "Lộ trình Google OR-Tools")
    st.pyplot(fig1)

with col2:
    st.metric("Transformer Attention Model (Độ dài)", f"{best_cost:.4f}", f"Gap: {gap:+.2f}% | {tf_time*1000:.2f} ms")
    fig2, ax2 = plt.subplots(figsize=(6, 5.5))
    if problem == "tsp":
        plot_tsp(ax2, coords, best_tour, f"Lộ trình Transformer ({decode_mode.split()[0]})")
    else:
        plot_cvrp(ax2, depot, coords, demand_raw, cap, best_tour, f"Lộ trình Transformer ({decode_mode.split()[0]})")
    st.pyplot(fig2)