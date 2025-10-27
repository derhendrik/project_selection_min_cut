from collections import deque, defaultdict

class Dinic:
    """
    Dinic max flow on a directed graph with capacity.
    We'll store graph as adjacency list of edges (to, cap, rev_index).
    """
    def __init__(self, n):
        self.n = n
        self.g = [[] for _ in range(n)]

    def add_edge(self, u, v, cap):
        # forward edge
        self.g[u].append([v, cap, len(self.g[v])])
        # backward edge (residual)
        self.g[v].append([u, 0,   len(self.g[u]) - 1])

    def max_flow(self, s, t):
        flow = 0
        INF = 10**18
        while True:
            level = [-1] * self.n
            q = deque([s])
            level[s] = 0
            # BFS to build level graph
            while q:
                u = q.popleft()
                for v, cap, rev in self.g[u]:
                    if cap > 0 and level[v] < 0:
                        level[v] = level[u] + 1
                        q.append(v)
            if level[t] < 0:
                break  # no more augmenting paths

            it = [0] * self.n  # iterator for DFS

            def dfs(u, f):
                if u == t:
                    return f
                while it[u] < len(self.g[u]):
                    v, cap, rev = self.g[u][it[u]]
                    if cap > 0 and level[u] + 1 == level[v]:
                        pushed = dfs(v, min(f, cap))
                        if pushed > 0:
                            # reduce forward cap
                            self.g[u][it[u]][1] -= pushed
                            # increase backward cap
                            self.g[v][rev][1] += pushed
                            return pushed
                    it[u] += 1
                return 0

            while True:
                pushed = dfs(s, INF)
                if pushed == 0:
                    break
                flow += pushed
        return flow

    def reachable_from(self, s):
        """After running max_flow, run a DFS/BFS on residual graph
        to get set of nodes still reachable from s."""
        seen = [False] * self.n
        q = deque([s])
        seen[s] = True
        while q:
            u = q.popleft()
            for v, cap, _ in self.g[u]:
                if cap > 0 and not seen[v]:
                    seen[v] = True
                    q.append(v)
        return seen


def solve_project_selection(projects):
    """
    projects: list of tuples (proj_id, profit, predecessors)
        - proj_id: hashable (int in your example)
        - profit: can be positive or negative
        - predecessors: list of proj_ids that MUST be done if this project is done

    Returns:
        chosen_projects: set of proj_ids with x_i = 1 in optimal solution
        total_profit: sum of profits of chosen projects
    """

    # Step 1: normalize node indices for flow graph
    # We'll map each project id -> internal index [0..n-1]
    proj_ids = [pid for (pid, _, _) in projects]
    id_to_idx = {pid: idx for idx, pid in enumerate(proj_ids)}
    n = len(projects)

    # We'll create a flow network with:
    #   node 0..n-1 = projects
    #   node n      = source (s)
    #   node n+1    = sink   (t)
    s = n
    t = n + 1
    dinic = Dinic(n + 2)

    # We need a "big M" capacity for precedence arcs.
    # Safe choice: sum of positive profits + absolute sum of negative profits + 1
    total_pos = 0
    total_neg_abs = 0
    for (_, p, _) in projects:
        if p > 0:
            total_pos += p
        else:
            total_neg_abs += -p
    BIG_M = total_pos + total_neg_abs + 1

    # Step 2: add edges based on profit
    # if p_i > 0: edge s -> i with capacity p_i
    # if p_i < 0: edge i -> t with capacity -p_i
    for (pid, p, preds) in projects:
        u = id_to_idx[pid]
        if p > 0:
            dinic.add_edge(s, u, p)
        elif p < 0:
            dinic.add_edge(u, t, -p)
        # p == 0 -> no direct capacity needed

    # Step 3: add precedence / dependency arcs
    # If project j depends on all predecessors in preds,
    # we enforce x_j <= x_pred for each pred in preds.
    #
    # In max-closure terms: add infinite-capacity edge j -> pred.
    for (pid, p, preds) in projects:
        j = id_to_idx[pid]
        for pred_id in preds:
            i = id_to_idx[pred_id]
            dinic.add_edge(j, i, BIG_M)

    # Step 4: run max flow
    cut_value = dinic.max_flow(s, t)

    # Step 5: recover min s-t cut:
    # All nodes reachable from s in residual graph are on source side.
    reachable = dinic.reachable_from(s)

    chosen_projects = {
        proj_ids[idx]
        for idx in range(n)
        if reachable[idx]  # still on source side
    }

    # Step 6: compute objective value directly
    total_profit = 0
    for (pid, p, _) in projects:
        if pid in chosen_projects:
            total_profit += p

    return chosen_projects, total_profit


if __name__ == "__main__":
    # Example input:
    # Format: (project_id, profit, [list_of_predecessor_ids])
    projects = [
        (1, -50, []),      # project 1 has profit -50, no prereqs
        (2, 100, [1]),     # project 2 profit +100, needs 1
        (3, -1000, [1,6]),
        (4, 500, [3]),
        (5, 200, [3]),
        (6, -100, []),
        (7, -500, [6]),
        (8, -100, [7]),
        (9, -100, [7]),
        (10, 900, [8,9])
    ]

    chosen, best_profit = solve_project_selection(projects)

    print("Chosen projects:", chosen)
    print("Total profit:", best_profit)