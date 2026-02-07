import numpy as np

def generate_points(n, seed=0, scale=100.0):
    rng = np.random.default_rng(seed)
    return rng.random((n, 2)) * scale

def distance_matrix(pts):
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))

def tour_length(perm, D):
    perm = np.asarray(perm)
    nxt = np.roll(perm, -1)
    return D[perm, nxt].sum()

def swap_delta(perm, i, j, D):
    """
    Calcule la variation de coût si on échange perm[i] et perm[j] (tour fermé).
    Retourne delta = new_cost - old_cost (donc delta < 0 => amélioration)
    """
    n = len(perm)
    if i == j:
        return 0.0
    if i > j:
        i, j = j, i

    a, b = perm[i], perm[j]

    im1 = (i - 1) % n
    ip1 = (i + 1) % n
    jm1 = (j - 1) % n
    jp1 = (j + 1) % n

    # voisins avant swap
    pi_m1, pi_p1 = perm[im1], perm[ip1]
    pj_m1, pj_p1 = perm[jm1], perm[jp1]

    # Cas spécial: i et j adjacents
    if ip1 == j:
        # ... pi_m1 - a - b - pj_p1 ...
        old = D[pi_m1, a] + D[a, b] + D[b, pj_p1]
        new = D[pi_m1, b] + D[b, a] + D[a, pj_p1]
        return new - old

    # Cas général (non-adjacent)
    old = (
        D[pi_m1, a] + D[a, pi_p1] +
        D[pj_m1, b] + D[b, pj_p1]
    )
    new = (
        D[pi_m1, b] + D[b, pi_p1] +
        D[pj_m1, a] + D[a, pj_p1]
    )
    return new - old

def hill_climb_swap(n=50, steps=50_000, seed=0):
    rng = np.random.default_rng(seed)

    pts = generate_points(n, seed=seed)
    D = distance_matrix(pts)

    # tour initial: 0..n-1
    perm = np.arange(n)
    cost = tour_length(perm, D)

    accepted = 0
    for _ in range(steps):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue

        delta = swap_delta(perm, i, j, D)
        if delta < 0:  # amélioration -> accepter
            perm[i], perm[j] = perm[j], perm[i]
            cost += delta
            accepted += 1
        # sinon: rejet (on ne change rien)

    return perm, cost, accepted, pts
