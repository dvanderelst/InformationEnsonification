import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist


def flatten_dims(arr, data_dims, repeat_dim=None, reduce_func=np.mean):
    data_dims = list(data_dims)

    if repeat_dim is not None and repeat_dim in data_dims:
        raise ValueError("repeat_dim should not be in data_dims")

    # Assume user gives fastest-changing axis last (C-style convention)
    # Reverse data_dims to match memory layout
    data_dims_ordered = list(data_dims[::-1])  # reverse

    all_axes = list(range(arr.ndim))
    non_data_axes = [ax for ax in all_axes if ax not in data_dims_ordered and ax != repeat_dim]
    new_order = non_data_axes + data_dims_ordered + ([repeat_dim] if repeat_dim is not None else [])
    arr = np.transpose(arr, axes=new_order)

    non_data_shape = [arr.shape[i] for i in range(len(non_data_axes))]
    data_shape = [arr.shape[i] for i in range(len(non_data_axes), len(non_data_axes) + len(data_dims_ordered))]
    flat_data_dim = int(np.prod(data_shape))

    if repeat_dim is not None:
        repeat_size = arr.shape[-1]
        arr = arr.reshape(*non_data_shape, flat_data_dim, repeat_size)
        return reduce_func(arr, axis=-1)
    else:
        arr = arr.reshape(*non_data_shape, flat_data_dim)
        return arr


def distance_matrix(data, compare_dim=0, metric='euclidean'):
    """
    Compute pairwise distances along one spatial dimension of a 4D array (X, Z, A, F).

    Parameters:
        data: np.ndarray, shape (X, Z, A, F)
        compare_dim: int, one of [0, 1, 2], dimension along which to compute pairwise distances
        metric: str or callable, passed to scipy.spatial.distance.cdist

    Returns:
        dist_matrix: np.ndarray, shape (N, N, ...), where N = size along compare_dim,
                     and ... = shape of remaining spatial dims (in original order)
    """
    if data.ndim != 4:
        raise ValueError("Expected input of shape (X, Z, A, F)")

    if compare_dim not in (0, 1, 2):
        raise ValueError("compare_dim must be one of 0 (X), 1 (Z), or 2 (A)")

    spatial_dims = [0, 1, 2]
    other_dims = [d for d in spatial_dims if d != compare_dim]
    transpose_order = [compare_dim] + other_dims + [3]  # bring compare_dim to front
    data_t = np.transpose(data, axes=transpose_order)  # shape: (N, M1, M2, F)

    N = data_t.shape[0]
    other_shape = data_t.shape[1:-1]
    F = data_t.shape[-1]

    reshaped = data_t.reshape(N, -1, F)  # shape: (N, M, F) where M = prod(other_shape)

    # Compute pairwise distances for each fixed combination of other spatial dims
    dist_matrices = []
    for i in range(reshaped.shape[1]):
        vectors = reshaped[:, i, :]  # shape: (N, F)
        dist_i = cdist(vectors, vectors, metric=metric)  # shape: (N, N)
        dist_matrices.append(dist_i)

    # Stack and reshape to final output
    dist_stack = np.stack(dist_matrices, axis=-1)  # (N, N, M)
    return dist_stack.reshape(N, N, *other_shape)


def diagonal_mean(dist_matrix, nan_self=True):
    """
    Compute the mean across signed diagonals (x1 - x2) of the first two axes
    of a symmetric distance matrix.

    Parameters:
        dist_matrix: np.ndarray of shape (X, X, Z, A)
        nan_self: bool, if True sets the mean at offset 0 (i.e., x1 == x2) to NaN

    Returns:
        result: np.ndarray of shape (2*X - 1, Z, A), where:
                - result[d + X - 1, z, a] is the mean of dist_matrix[x1, x2, z, a]
                  for all (x1, x2) such that (x1 - x2) == d
                - d ∈ [-X+1, ..., 0, ..., +X-1]
    """
    X, _, *rest = dist_matrix.shape
    result = np.zeros((2 * X - 1, *rest))

    signed_diff = np.subtract.outer(np.arange(X), np.arange(X))  # shape (X, X)

    for d in range(-X + 1, X):  # d ∈ [-X+1, ..., +X-1]
        mask = signed_diff == d
        d_index = d + X - 1  # shift to index 0-based

        for idx in np.ndindex(*rest):
            values = dist_matrix[(...,) + idx][mask]
            if d == 0 and nan_self:
                result[(d_index,) + idx] = np.nan
            else:
                result[(d_index,) + idx] = np.nanmean(values) if values.size > 0 else np.nan

    return result


def plot_profiles(data, labels, ax=None, colormap=None, x=None, legend=False, **kwargs):
    """
    Plot multiple profiles from a 2D array and label each using the corresponding label.

    Parameters:
        data: np.ndarray, shape (n_points, n_lines) — one column per line
        labels: array-like of length n_lines
        ax: optional matplotlib Axes object; if None, uses current Axes
        colormap: optional string or Colormap, used to assign colors to lines
        x: optional x-axis values; if None, inferred as symmetric range around 0
        **kwargs: additional keyword arguments passed to plot()

    Returns:
        ax: the matplotlib Axes object used
    """
    if ax is None:
        ax = plt.gca()

    data = data.T  # data[i] is the i-th profile
    n_lines, n_points = data.shape

    if x is None:
        half = n_points // 2
        x = np.arange(-half, -half + n_points)

    if colormap is not None:
        cmap = cm.get_cmap(colormap)
        colors = cmap(np.linspace(0, 1, n_lines))
    else:
        colors = [None] * n_lines

    for i, label in enumerate(labels):
        ax.plot(x, data[i], label=str(label), color=colors[i], **kwargs)

    if legend: ax.legend()
    return ax
