import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=128, n_heads=8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, q, k, v):
        B, N, D = q.shape
        q = self.W_q(q).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(k).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(v).view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        return self.W_o(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model=128, n_heads=8):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.norm1(x + self.mha(x, x, x))
        x = self.norm2(x + self.ffn(x))
        return x


class AttentionModel(nn.Module):
    """
    Transformer Attention Model (Kool et al., 2019) cho TSP và CVRP.
    - Encoder: Multi-Head Self-Attention (không dùng Positional Encoding).
    - Decoder: Sinh lộ trình từng bước kết hợp Context Embedding và Dynamic Masking.
    """

    def __init__(self, problem="tsp", d_model=128, n_heads=8, n_layers=3, clip_logits=10.0):
        super().__init__()
        self.problem = problem
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.clip_logits = clip_logits

        if problem == "tsp":
            self.init_embed = nn.Linear(2, d_model)
            ctx_dim = d_model * 3
            self.first_placeholder = nn.Parameter(torch.randn(1, d_model))
            self.last_placeholder = nn.Parameter(torch.randn(1, d_model))
        elif problem == "cvrp":
            self.depot_embed = nn.Linear(2, d_model)
            self.node_embed = nn.Linear(3, d_model)  # (x, y, demand)
            ctx_dim = d_model * 2 + 1
        else:
            raise ValueError("problem phải là 'tsp' hoặc 'cvrp'")

        self.encoder = nn.ModuleList([EncoderLayer(d_model, n_heads) for _ in range(n_layers)])

        # Decoder projections
        self.W_ctx = nn.Linear(ctx_dim, d_model)
        self.W_glimpse_k = nn.Linear(d_model, d_model, bias=False)
        self.W_glimpse_v = nn.Linear(d_model, d_model, bias=False)
        self.W_glimpse_out = nn.Linear(d_model, d_model, bias=False)
        self.W_logit_k = nn.Linear(d_model, d_model, bias=False)

    def encode(self, data):
        if self.problem == "tsp":
            h = self.init_embed(data["coords"])
        else:
            depot_h = self.depot_embed(data["depot"])  # (B, 1, D)
            node_input = torch.cat([data["coords"], data["demand"].unsqueeze(-1)], dim=-1)
            node_h = self.node_embed(node_input)  # (B, N, D)
            h = torch.cat([depot_h, node_h], dim=1)  # (B, N+1, D)

        for layer in self.encoder:
            h = layer(h)
        return h

    def _pointer_step(self, ctx, glimpse_k, glimpse_v, logit_k, mask, greedy=False):
        B, M, D = logit_k.shape
        q = self.W_ctx(ctx).view(B, self.n_heads, 1, self.d_k)

        # Multi-head glimpse
        scores = torch.matmul(q, glimpse_k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(mask.view(B, 1, 1, M), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        glimpse = torch.matmul(attn, glimpse_v).transpose(1, 2).contiguous().view(B, D)
        q_final = self.W_glimpse_out(glimpse)

        # Single-head pointer
        logits = torch.matmul(logit_k, q_final.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.d_k)
        logits = self.clip_logits * torch.tanh(logits)
        logits = logits.masked_fill(mask, float("-inf"))
        probs = torch.softmax(logits, dim=-1)

        if greedy:
            action = probs.argmax(dim=-1)
        else:
            action = torch.multinomial(probs, 1).squeeze(-1)

        log_prob = torch.log(probs.gather(1, action.unsqueeze(-1)).squeeze(-1) + 1e-10)
        return action, log_prob

    def forward(self, data, greedy=False):
        h = self.encode(data)
        B, M, D = h.shape
        device = h.device
        graph_embed = h.mean(dim=1)

        glimpse_k = self.W_glimpse_k(h).view(B, M, self.n_heads, self.d_k).transpose(1, 2)
        glimpse_v = self.W_glimpse_v(h).view(B, M, self.n_heads, self.d_k).transpose(1, 2)
        logit_k = self.W_logit_k(h)

        if self.problem == "tsp":
            coords = data["coords"]
            visited = torch.zeros(B, M, dtype=torch.bool, device=device)
            tours = []
            total_log_prob = torch.zeros(B, device=device)
            first_idx = None
            last_idx = None

            for step in range(M):
                if step == 0:
                    first_h = self.first_placeholder.expand(B, D)
                    last_h = self.last_placeholder.expand(B, D)
                else:
                    first_h = h.gather(1, first_idx.view(B, 1, 1).expand(B, 1, D)).squeeze(1)
                    last_h = h.gather(1, last_idx.view(B, 1, 1).expand(B, 1, D)).squeeze(1)

                ctx = torch.cat([graph_embed, first_h, last_h], dim=-1)
                action, log_prob = self._pointer_step(ctx, glimpse_k, glimpse_v, logit_k, visited, greedy)

                if step == 0:
                    first_idx = action
                last_idx = action
                visited = visited.scatter(1, action.unsqueeze(-1), True)
                tours.append(action)
                total_log_prob = total_log_prob + log_prob

            tours = torch.stack(tours, dim=1)  # (B, N)
            ordered = coords.gather(1, tours.unsqueeze(-1).expand(B, M, 2))
            rolled = torch.roll(ordered, shifts=-1, dims=1)
            tour_length = (ordered - rolled).norm(p=2, dim=-1).sum(dim=-1)
            return tour_length, total_log_prob, tours

        else:  # CVRP
            all_coords = torch.cat([data["depot"], data["coords"]], dim=1)  # (B, N+1, 2)
            all_demands = torch.cat([torch.zeros(B, 1, device=device), data["demand"]], dim=1)  # (B, N+1)

            visited = torch.zeros(B, M, dtype=torch.bool, device=device)
            rem_cap = torch.ones(B, device=device)
            cur_idx = torch.zeros(B, dtype=torch.long, device=device)
            tours = [cur_idx]
            total_log_prob = torch.zeros(B, device=device)

            max_steps = 2 * (M - 1) + 2
            for _ in range(max_steps):
                all_customers_done = visited[:, 1:].all(dim=-1)
                if (all_customers_done & (cur_idx == 0)).all():
                    break

                # Mask khách hàng đã thăm hoặc vượt tải trọng còn lại
                cust_mask = visited[:, 1:] | (all_demands[:, 1:] > rem_cap.unsqueeze(-1) + 1e-6)
                # Không cho đứng yên tại kho nếu vẫn còn khách chưa thăm
                depot_mask = (cur_idx == 0) & (~all_customers_done)
                mask = torch.cat([depot_mask.unsqueeze(-1), cust_mask], dim=1)

                cur_h = h.gather(1, cur_idx.view(B, 1, 1).expand(B, 1, D)).squeeze(1)
                ctx = torch.cat([graph_embed, cur_h, rem_cap.unsqueeze(-1)], dim=-1)
                action, log_prob = self._pointer_step(ctx, glimpse_k, glimpse_v, logit_k, mask, greedy)

                # Cập nhật trạng thái
                at_depot = action == 0
                rem_cap = torch.where(
                    at_depot,
                    torch.ones_like(rem_cap),
                    rem_cap - all_demands.gather(1, action.unsqueeze(-1)).squeeze(-1),
                )
                # Đánh dấu khách hàng đã thăm (không đánh dấu kho index 0)
                non_depot_mask = ~at_depot
                if non_depot_mask.any():
                    visited = visited.scatter(1, action.unsqueeze(-1), non_depot_mask.unsqueeze(-1) | visited.gather(1, action.unsqueeze(-1)))

                cur_idx = action
                tours.append(action)
                total_log_prob = total_log_prob + log_prob

            tours = torch.stack(tours, dim=1)  # (B, T)
            ordered = all_coords.gather(1, tours.unsqueeze(-1).expand(B, tours.size(1), 2))
            tour_length = (ordered[:, 1:] - ordered[:, :-1]).norm(p=2, dim=-1).sum(dim=-1)
            return tour_length, total_log_prob, tours