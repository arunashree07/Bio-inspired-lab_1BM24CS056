import random
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_random_graph(num_nodes: int = 16, edge_prob: float = 0.25, seed: int = 42):
    rng = random.Random(seed)
    src, dst = [], []
    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):
            if rng.random() < edge_prob:
                src.extend([u, v])
                dst.extend([v, u])
    return torch.tensor([src, dst], dtype=torch.long)


class GraphNCA(nn.Module):
    def __init__(self, state_dim: int = 16, num_colors: int = 4, hidden_dim: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.num_colors = num_colors

        self.update_mlp = nn.Sequential(
            nn.Linear(state_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        nn.init.zeros_(self.update_mlp[-1].weight)
        nn.init.zeros_(self.update_mlp[-1].bias)
        self.readout = nn.Linear(state_dim, num_colors)

    def step(self, h: torch.Tensor, edge_index: torch.Tensor, update_prob: float = 0.8) -> torch.Tensor:
        num_nodes = h.size(0)
        src, dst = edge_index

        msg = h[src]
        mean_nbr = torch.zeros_like(h)
        count = torch.zeros(num_nodes, 1, device=h.device, dtype=h.dtype)
        mean_nbr.index_add_(0, dst, msg)
        count.index_add_(0, dst, torch.ones(src.size(0), 1, device=h.device, dtype=h.dtype))
        mean_nbr = mean_nbr / count.clamp(min=1.0)

        max_nbr = torch.full_like(h, float("-inf"))
        max_nbr.scatter_reduce_(0, dst.unsqueeze(1).expand_as(msg), msg, reduce="amax", include_self=False)
        max_nbr = torch.where(torch.isfinite(max_nbr), max_nbr, torch.zeros_like(max_nbr))

        dh = self.update_mlp(torch.cat([h, mean_nbr, max_nbr], dim=-1))
        if self.training and update_prob < 1.0:
            mask = (torch.rand(num_nodes, 1, device=h.device) < update_prob).to(h.dtype)
            dh = dh * mask
        return h + dh

    def forward(self, num_nodes: int, edge_index: torch.Tensor, steps: int = 12, update_prob: float = 0.8):
        device = edge_index.device
        h = torch.randn(num_nodes, self.state_dim, device=device) * 0.1
        logits_traj = []
        for _ in range(steps):
            h = self.step(h, edge_index, update_prob=update_prob)
            logits_traj.append(self.readout(h))
        return logits_traj[-1], logits_traj


def soft_conflict_loss(logits: torch.Tensor, edge_index: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    probs = F.softmax(logits / temperature, dim=-1)
    src, dst = edge_index
    return (probs[src] * probs[dst]).sum(dim=-1).mean()


def count_conflicts(colors: torch.Tensor, edge_index: torch.Tensor) -> int:
    src, dst = edge_index
    return int((colors[src] == colors[dst]).sum().item()) // 2


def repair_conflicts(colors: torch.Tensor, edge_index: torch.Tensor, num_colors: int, max_passes: int = 20):
    colors = colors.clone()
    num_nodes = colors.size(0)
    adj = [[] for _ in range(num_nodes)]
    for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        adj[u].append(v)

    for _ in range(max_passes):
        changed = False
        for u in range(num_nodes):
            nbr_colors = [colors[v].item() for v in adj[u]]
            if colors[u].item() in nbr_colors:
                counts = [nbr_colors.count(c) for c in range(num_colors)]
                best_c = min(range(num_colors), key=lambda c: counts[c])
                if best_c != colors[u].item():
                    colors[u] = best_c
                    changed = True
        if not changed or count_conflicts(colors, edge_index) == 0:
            break
    return colors


def print_coloring_report(name: str, colors: torch.Tensor, edge_index: torch.Tensor, num_colors: int):
    total_edges = edge_index.size(1) // 2
    conflicts = count_conflicts(colors, edge_index)
    status = "VALID (0 conflicts)" if conflicts == 0 else f"PARTIAL ({conflicts}/{total_edges} conflicting edges)"
    print(f"\n--- {name} | {status} ---")
    for c in range(num_colors):
        nodes = [i for i, col in enumerate(colors.tolist()) if col == c]
        print(f"  Color {c}: {nodes}")


def run_demo():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_colors = 4
    model = GraphNCA(state_dim=16, num_colors=num_colors, hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    for epoch in range(1, 401):
        model.train()
        edge_index = make_random_graph(num_nodes=16, edge_prob=0.22, seed=epoch).to(device)
        _, traj = model(num_nodes=16, edge_index=edge_index, steps=14, update_prob=0.8)
        loss = sum(soft_conflict_loss(step_logits, edge_index) for step_logits in traj[-8:]) / 8.0

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    test_edges = make_random_graph(num_nodes=20, edge_prob=0.20, seed=999).to(device)
    with torch.no_grad():
        final_logits, traj = model(num_nodes=20, edge_index=test_edges, steps=16, update_prob=1.0)

    step_conflicts = [count_conflicts(step_logits.argmax(dim=-1), test_edges) for step_logits in traj]
    print("Conflicts per cellular step:", step_conflicts)

    raw_colors = final_logits.argmax(dim=-1)
    print_coloring_report("Raw GraphNCA Output", raw_colors, test_edges, num_colors)

    repaired_colors = repair_conflicts(raw_colors, test_edges, num_colors)
    print_coloring_report("After Local Conflict Repair", repaired_colors, test_edges, num_colors)


if __name__ == "__main__":
    run_demo()
