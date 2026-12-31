"""Deterministic, dependency-free PCA and k-means clustering."""
import math

import core


_MAX_ROWS = 10_000
_MAX_FEATURES = 64
_MAX_CELLS = 500_000
_MAX_ABS = 1e100


def _matrix(x):
    if not isinstance(x, list) or not 2 <= len(x) <= _MAX_ROWS:
        raise core.StatsError(f"x must be a list of 2..{_MAX_ROWS} observation rows")
    if any(not isinstance(row, list) for row in x):
        raise core.StatsError("x must be a rectangular list of numeric rows")
    p = len(x[0])
    if not 1 <= p <= _MAX_FEATURES or len(x) * p > _MAX_CELLS:
        raise core.StatsError(
            f"x must have 1..{_MAX_FEATURES} features and at most {_MAX_CELLS} cells")
    if any(len(row) != p for row in x):
        raise core.StatsError("x must be rectangular with equal-length rows")
    values = [[core.num(v, f"x[{i}][{j}]") for j, v in enumerate(row)]
              for i, row in enumerate(x)]
    if any(abs(v) > _MAX_ABS for row in values for v in row):
        raise core.StatsError(f"absolute x values must not exceed {_MAX_ABS:g}")
    return values, p


def _prepare(x, standardize):
    if not isinstance(standardize, bool):
        raise core.StatsError("standardize must be true or false")
    n, p = len(x), len(x[0])
    means = [sum(row[j] for row in x) / n for j in range(p)]
    scales = [1.0] * p
    if standardize:
        # Sample SD makes the covariance of standardized columns a correlation matrix.
        scales = [math.sqrt(sum((row[j] - means[j]) ** 2 for row in x) / (n - 1))
                  for j in range(p)]
        if any(not math.isfinite(s) or s == 0 for s in scales):
            raise core.StatsError("standardize=true requires every feature to vary")
    transformed = [[(row[j] - means[j]) / scales[j] for j in range(p)] for row in x]
    if any(not math.isfinite(v) for row in transformed for v in row):
        raise core.StatsError("transformed x contains a non-finite value")
    return transformed, means, scales


def _jacobi_symmetric(a, tolerance=1e-12):
    """Cyclic Jacobi eigensolver for small real symmetric matrices."""
    n = len(a)
    m = [row[:] for row in a]
    v = [[float(i == j) for j in range(n)] for i in range(n)]
    converged = False
    for _ in range(100):
        diagonal = max((abs(m[i][i]) for i in range(n)), default=0.0)
        largest = max((abs(m[i][j]) for i in range(n) for j in range(i + 1, n)),
                      default=0.0)
        if largest <= tolerance * max(1.0, diagonal):
            converged = True
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = m[p][q]
                if abs(apq) <= tolerance * max(1.0, abs(m[p][p]), abs(m[q][q])):
                    continue
                tau = (m[q][q] - m[p][p]) / (2.0 * apq)
                t = math.copysign(1.0, tau) / (abs(tau) + math.hypot(1.0, tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                app, aqq = m[p][p], m[q][q]
                m[p][p] = app - t * apq
                m[q][q] = aqq + t * apq
                m[p][q] = m[q][p] = 0.0
                for r in range(n):
                    if r == p or r == q:
                        continue
                    arp, arq = m[r][p], m[r][q]
                    m[r][p] = m[p][r] = c * arp - s * arq
                    m[r][q] = m[q][r] = s * arp + c * arq
                for r in range(n):
                    vrp, vrq = v[r][p], v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
    if not converged:
        diagonal = max((abs(m[i][i]) for i in range(n)), default=0.0)
        largest = max((abs(m[i][j]) for i in range(n) for j in range(i + 1, n)),
                      default=0.0)
        converged = largest <= tolerance * max(1.0, diagonal)
    if not converged:
        raise core.StatsError("PCA eigensolver did not converge; reduce feature scale or dimension")
    # Stable ordering: eigenvalue descending, then original coordinate index.
    order = sorted(range(n), key=lambda j: (-m[j][j], j))
    eigenvalues, components = [], []
    for col in order:
        vec = [v[row][col] for row in range(n)]
        # Canonical sign: first maximum-magnitude loading is non-negative.
        pivot = max(range(n), key=lambda i: abs(vec[i]))
        if vec[pivot] < 0:
            vec = [-z for z in vec]
        eigenvalues.append(m[col][col])
        components.append(vec)
    return eigenvalues, components


def _pca(x, components, standardize, digits, rounding):
    rows, p = _matrix(x)
    if isinstance(components, bool) or (components is not None and
            (not isinstance(components, int) or not 1 <= components <= p)):
        raise core.StatsError(f"components must be an integer in 1..{p}")
    z, means, scales = _prepare(rows, standardize)
    n = len(z)
    cov = [[sum(row[i] * row[j] for row in z) / (n - 1) for j in range(p)]
           for i in range(p)]
    if any(not math.isfinite(v) for row in cov for v in row):
        raise core.StatsError("PCA covariance overflowed; rescale x")
    eigenvalues, vectors = _jacobi_symmetric(cov)
    # Round tiny negative numerical residue to zero, but reject a material negative.
    total = sum(eigenvalues)
    if not math.isfinite(total) or total <= 0:
        raise core.StatsError("PCA requires positive total feature variance")
    if min(eigenvalues) < -1e-10 * max(1.0, total):
        raise core.StatsError("PCA covariance was not numerically positive semidefinite")
    eigenvalues = [max(0.0, ev) for ev in eigenvalues]
    ratios = [ev / sum(eigenvalues) for ev in eigenvalues]
    count = components or p
    loadings = vectors[:count]
    scores = [[sum(row[j] * vec[j] for j in range(p)) for vec in loadings]
              for row in z]
    out = {"operation": "pca", "n_observations": n, "n_features": p,
           "n_components": count, "standardized": standardize,
           "means": means, "scales": scales,
           "eigenvalues": eigenvalues[:count],
           "explained_variance_ratio": ratios[:count],
           "cumulative_explained_variance_ratio": sum(ratios[:count]),
           "components": loadings, "scores": scores,
           "method": "sample-covariance PCA with cyclic symmetric Jacobi eigensolver",
           "sign_convention": "largest-absolute loading is positive; first index breaks ties"}
    out["formatted"] = (
        f"PCA: {count} component(s); cumulative explained variance "
        f"{core.fmt(out['cumulative_explained_variance_ratio'] * 100, digits, rounding)}%")
    return out


def _squared_distance(a, b):
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def _kmeans(x, k, standardize, max_iter, tolerance, digits, rounding):
    rows, p = _matrix(x)
    n = len(rows)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= min(n, 20):
        raise core.StatsError(f"k must be an integer in 1..min(n_observations, 20) ({min(n, 20)})")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or not 1 <= max_iter <= 1000:
        raise core.StatsError("max_iter must be an integer in 1..1000")
    tolerance = core.num(tolerance, "tolerance")
    if tolerance <= 0:
        raise core.StatsError("tolerance must be > 0")
    # Bound the worst-case Lloyd assignment loop before doing quadratic work.
    if n * k * p * max_iter > 50_000_000:
        raise core.StatsError("k-means workload exceeds 50000000 distance-coordinate operations; lower max_iter or k")
    prepared, means, scales = _prepare(rows, standardize)
    # K-means uses original coordinates by default (unlike PCA, which always
    # centers). With standardize=true, use z scores for distances and fitting.
    z = prepared if standardize else rows
    # Deterministic farthest-first seeds: first input row, then farthest from its
    # nearest seed. Strict '>' retains the lowest row index on distance ties.
    centers = [z[0][:]]
    chosen = {0}
    while len(centers) < k:
        best_i, best_d = None, -1.0
        for i, row in enumerate(z):
            if i in chosen:
                continue
            d = min(_squared_distance(row, center) for center in centers)
            if d > best_d:
                best_i, best_d = i, d
        if best_i is None or best_d <= 0:
            raise core.StatsError("k exceeds the number of distinct observations")
        centers.append(z[best_i][:])
        chosen.add(best_i)
    previous = None
    converged = False
    labels = [0] * n
    counts = [0] * k
    for iteration in range(1, max_iter + 1):
        labels = [min(range(k), key=lambda ci: _squared_distance(row, centers[ci]))
                  for row in z]
        counts = [labels.count(ci) for ci in range(k)]
        if any(count == 0 for count in counts):
            # Re-seed empties at the greatest-error point belonging to a cluster
            # with >1 member; row-order tie breaking makes this reproducible.
            for empty in [ci for ci, count in enumerate(counts) if count == 0]:
                candidates = [i for i, label in enumerate(labels) if counts[label] > 1]
                if not candidates:
                    raise core.StatsError("k-means could not recover an empty cluster")
                point = max(candidates,
                            key=lambda i: (_squared_distance(z[i], centers[labels[i]]), -i))
                donor = labels[point]
                labels[point] = empty
                counts[empty] = 1
                counts[donor] -= 1
        updated = [[sum(z[i][j] for i, label in enumerate(labels) if label == ci) / counts[ci]
                    for j in range(p)] for ci in range(k)]
        labels_stable = previous == labels
        centers = updated
        if labels_stable:
            converged = True
            break
        previous = labels[:]
    # Re-assign once to final means so labels/counts and inertia correspond to
    # the returned centers, including when the iteration limit is reached.
    labels = [min(range(k), key=lambda ci: _squared_distance(row, centers[ci]))
              for row in z]
    counts = [labels.count(ci) for ci in range(k)]
    if any(c == 0 for c in counts):
        # Keep the last complete partition if a max-iteration boundary would
        # otherwise turn a cluster empty during this final nearest-center pass.
        converged = False
        labels = previous if previous is not None else labels
        counts = [labels.count(ci) for ci in range(k)]
    inertia = sum(_squared_distance(row, centers[label]) for row, label in zip(z, labels))
    if not math.isfinite(inertia):
        raise core.StatsError("k-means inertia overflowed; rescale x")
    output_centers = centers if not standardize else [
        [means[j] + center[j] * scales[j] for j in range(p)] for center in centers]
    out = {"operation": "kmeans", "n_observations": n, "n_features": p,
           "k": k, "standardized": standardize, "means": means, "scales": scales,
           "labels": labels, "centers": output_centers,
           "cluster_counts": counts,
           "inertia": inertia, "iterations": iteration, "converged": converged,
           "initialization": "deterministic farthest-first (first input row seed)",
           "method": "Lloyd k-means; nearest-center ties choose the lowest cluster index"}
    if standardize:
        out["standardized_centers"] = centers
        out["inertia_space"] = "standardized feature coordinates"
    out["formatted"] = (f"K-means: k={k}, inertia={core.fmt(inertia, digits, rounding)}, "
                        f"iterations={iteration}, converged={str(converged).lower()}")
    return out


def unsupervised(op, x, k=None, components=None, standardize=False,
                 max_iter=300, tolerance=1e-8, digits=None,
                 rounding="half_even"):
    """Run deterministic PCA or k-means on a rows-by-features numeric matrix.

    ``pca`` returns sample-covariance eigenvalues, variance ratios, component
    loadings and observation scores. ``kmeans`` returns zero-based cluster
    labels, centers, counts, inertia and a convergence diagnostic. Standardizing
    uses each column's sample SD. No random initialization is used.
    """
    if op not in ("pca", "kmeans"):
        raise core.StatsError("op must be pca|kmeans")
    core.fmt(0.0, digits, rounding)  # validate formatting settings up front
    if op == "pca":
        if k is not None:
            raise core.StatsError("k is only valid for op=kmeans")
        if max_iter != 300 or tolerance != 1e-8:
            raise core.StatsError("max_iter and tolerance apply only to op=kmeans")
        return _pca(x, components, standardize, digits, rounding)
    if components is not None:
        raise core.StatsError("components is only valid for op=pca")
    return _kmeans(x, k, standardize, max_iter, tolerance, digits, rounding)
