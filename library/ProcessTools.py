import math

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.feature_selection import mutual_info_classif


def fit_and_plot_linear_model(x, y, show_ci=True):
    """
    Fits a linear model y = a * x + b, plots the data and the fitted line,
    and returns fit statistics.

    Parameters:
        x: 1D array of x values
        y: 1D array of y values
        show_ci: whether to plot a 95% confidence interval for the fit line

    Returns:
        dict with slope, intercept, r_squared, p_value, std_err
    """
    x = np.asarray(x)
    y = np.asarray(y)
    assert x.shape == y.shape, "x and y must have the same shape"

    # Fit linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value ** 2

    # Prepare line for plotting
    x_fit = np.linspace(np.min(x), np.max(x), 200)
    y_fit = slope * x_fit + intercept

    plt.figure(figsize=(6, 4))
    plt.scatter(x, y, label='Data', color='blue', alpha=0.6)
    plt.plot(x_fit, y_fit, label=f'Fit: y = {slope:.2f}x + {intercept:.2f}', color='red')

    # 95% confidence interval for the regression line
    if show_ci:
        n = len(x)
        t = stats.t.ppf(0.975, df=n - 2)
        s_err = np.sqrt(np.sum((y - (slope * x + intercept)) ** 2) / (n - 2))
        ci = t * s_err * np.sqrt(1 / n + (x_fit - np.mean(x)) ** 2 / np.sum((x - np.mean(x)) ** 2))
        plt.fill_between(x_fit, y_fit - ci, y_fit + ci, color='red', alpha=0.2, label='95% CI')

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Linear Fit")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return {
        'slope': slope,
        'intercept': intercept,
        'r_squared': r_squared,
        'p_value': p_value,
        'std_err': std_err
    }


def plot_component_residual_distributions(residuals, group_size=5, max_groups=None, bins=100, cols=2):
    """
    Plots KDEs of residuals for components in groups using a 2D grid layout.
    Parameters:
        residuals: array of shape (n_components, n_samples)
        group_size: how many components to overlay per subplot
        max_groups: maximum number of subplot groups (optional)
        bins: number of histogram bins if hist is used instead of KDE
        cols: number of subplot columns
    """
    n_components = residuals.shape[0]
    n_groups = (n_components + group_size - 1) // group_size
    if max_groups is not None:
        n_groups = min(n_groups, max_groups)
    rows = math.ceil(n_groups / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3), sharex=True)
    axes = np.array(axes).reshape(-1)  # flatten in case rows == 1
    for g in range(n_groups):
        ax = axes[g]
        start = g * group_size
        end = min(start + group_size, n_components)
        # for i in range(start, end):
        #     sns.kdeplot(residuals[i], ax=ax, label=f'C{i}', linewidth=1.5)
        for i in range(start, end):
            hist_vals, bin_edges = np.histogram(residuals[i], bins=bins, density=True)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            ax.plot(bin_centers, hist_vals, label=f'C{i}', linewidth=1.5)
        ax.set_title(f'Components {start}–{end - 1}', fontsize=10)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True)
    # Hide any unused subplots
    for i in range(n_groups, len(axes)):
        axes[i].axis('off')
    plt.tight_layout()
    plt.show()


def get_component_residuals(transformed):
    """
    Extracts residuals (measurement - local mean) for each component across all repeats,
    collapsing across other dimensions (e.g., spatial position, yaw, ear).
    Parameters:
        transformed: ndarray of shape (..., n_repeats, n_components, n_ears)
    Returns:
        residual_matrix: ndarray of shape (n_components, total_repeat_samples)
    """
    # Assume: repeats and components are next-to-last and second-to-last dims
    *prefix_dims, n_repeats, n_components, n_ears = transformed.shape
    # Move relevant axes to the front for reshaping
    data = transformed.reshape(-1, n_repeats, n_components, n_ears)  # shape: (N, R, C, E)
    all_residuals = []
    for ear in range(n_ears):
        ear_data = data[:, :, :, ear]  # shape: (N, R, C)
        # Compute per-location mean across repeats
        mean_per_location = np.mean(ear_data, axis=1, keepdims=True)  # shape: (N, 1, C)
        # Residuals: subtract per-location mean
        residuals = ear_data - mean_per_location  # shape: (N, R, C)
        # Transpose and reshape to (C, N*R)
        residual_matrix = residuals.transpose(2, 0, 1).reshape(n_components, -1)
        all_residuals.append(residual_matrix)
    # Concatenate across ears (along samples axis)
    return np.concatenate(all_residuals, axis=1)  # shape: (n_components, total_samples)


def compute_mutual_information(transformed1, transformed2, random_state=0):
    """
    Computes mutual information between each component and the binary class label
    (0 = situation 1, 1 = situation 2).

    Parameters:
        transformed1: ndarray of shape (n_samples1, n_components)
        transformed2: ndarray of shape (n_samples2, n_components)
        random_state: seed for reproducibility

    Returns:
        mi: ndarray of shape (n_components,), mutual information for each component
    """
    X = np.vstack([transformed1, transformed2])
    y = np.array([0] * len(transformed1) + [1] * len(transformed2))

    mi = mutual_info_classif(X, y, discrete_features=False, random_state=random_state)
    return mi


def gaussian_likelihood(measurements_pca, reference_pca, return_log=False, set_var=None):
    """
    Estimate likelihoods of `measurements_pca` under a multivariate Gaussian
    with diagonal covariance estimated from `reference_pca`.

    Assumes features are independent (no covariance), and normally distributed.

    Parameters:
        measurements_pca: array (n_measurements, n_components)
        reference_pca: array (n_reference_samples, n_components)
        return_log: if True, return log-likelihoods

    Returns:
        (n_measurements,) array of likelihoods or log-likelihoods
    """
    mu = np.mean(reference_pca, axis=0)  # shape: (n_components,)
    var = np.var(reference_pca, axis=0, ddof=1)  # shape: (n_components,)
    if set_var is not None: var = np.ones_like(var) * set_var
    var = np.where(var == 0, 1e-10, var)  # avoid divide-by-zero
    diff = measurements_pca - mu  # shape: (n_measurements, n_components)
    squared_mahalanobis = np.sum((diff ** 2) / var, axis=1)  # shape: (n_measurements,)
    d = measurements_pca.shape[1]
    log_coeff = -0.5 * (d * np.log(2 * np.pi) + np.sum(np.log(var)))
    log_likelihood = log_coeff - 0.5 * squared_mahalanobis
    return log_likelihood if return_log else np.exp(log_likelihood)


def kde_likelihood(measurements_pca, reference_pca, bw_method='scott', return_log=False):
    """
    Estimate likelihoods of `measurements_pca` under a product of 1D KDEs,
    where each KDE is fit to a column of `reference_pca`.

    Assumes independent PCA components (diagonal structure).
    """
    n_components = reference_pca.shape[1]
    n_measurements = measurements_pca.shape[0]
    # Fit KDE per component (column)
    kdes = [gaussian_kde(reference_pca[:, i], bw_method=bw_method) for i in range(n_components)]
    # Evaluate log densities to avoid underflow
    log_likelihoods = np.zeros((n_measurements, n_components))
    for i, kde in enumerate(kdes):
        log_likelihoods[:, i] = np.log(kde.evaluate(measurements_pca[:, i]))
    # Sum across dimensions (since log P(x) = sum log P_j(x_j))
    total_log_likelihoods = np.sum(log_likelihoods, axis=1)
    return total_log_likelihoods if return_log else np.exp(total_log_likelihoods)


def remove_constant_columns(data):
    return data[:, data.std(axis=0) != 0]


def matrix_correlation(a, b, verbose=False):
    if a.shape != b.shape:
        raise ValueError("Inputs must have the same shape")

    std_a = np.std(a, axis=0)
    std_b = np.std(b, axis=0)
    valid = (std_a > 0) & (std_b > 0)

    if verbose:
        total = a.shape[1]
        skipped = total - np.sum(valid)
        print(f"Skipped {skipped} of {total} features due to zero variance.")

    corrs = [np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(a.shape[1]) if valid[i]]
    return np.mean(corrs) if corrs else np.nan  # return nan if nothing valid


def flatten_data_array(data_array, concatenate=True):
    reshaped = data_array.reshape(-1, *data_array.shape[-2:])
    if not concatenate: return reshaped
    reshaped = np.concatenate([reshaped[..., 0], reshaped[..., 1]], axis=-1)
    return reshaped


def unflatten(flat_array, data_array, features=None, depth=None, squeeze=False):
    if features is None: features = data_array.shape[-2]
    target_shape = np.array(list(data_array.shape[:-2]) + [features])
    target_size = np.prod(target_shape)
    if depth is None: depth = int(flat_array.size / target_size)
    target_shape = np.array(list(data_array.shape[:-2]) + [features, depth])
    result = flat_array.reshape(target_shape)
    if squeeze: result = np.squeeze(result)
    return result
