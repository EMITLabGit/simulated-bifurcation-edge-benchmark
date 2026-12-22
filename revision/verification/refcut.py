"""The whole independent reference: read the graph file, count cut edges. Nothing else."""
def read_edges(path):
    with open(path) as f:
        n, m = map(int, f.readline().split())
        edges = [tuple(map(int, line.split())) for line in f if line.strip()]
    assert len(edges) == m
    return n, [(i - 1, j - 1, w) for i, j, w in edges]   # file is 1-based

def cut_value(edges, spins):
    """spins: list of +1/-1. An edge counts when its two ends have different spins."""
    return sum(w for i, j, w in edges if spins[i] != spins[j])
