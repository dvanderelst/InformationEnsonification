import math
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import logsumexp
import matplotlib.cm as cm


def check_shape(arr, expected_shape, msg="Shape mismatch: expected {}, got {}"):
    """
    Check if the array has the expected shape.

    Parameters:
        arr (np.ndarray): The array to check.
        expected_shape (tuple): The expected shape.
        msg (str): The error message template. Use `{}` to insert shapes.

    Raises:
        ValueError: If the shape doesn't match.
    """
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Expected a numpy array, got {type(arr)}")

    if arr.shape != expected_shape:
        raise ValueError(msg.format(expected_shape, arr.shape))


class Reshaper:
    def __init__(self, data_array=None):
        self.dimension_order = ['x', 'y', 'yaw', 'repeats', 'samples', 'ears']
        self.n_x_positions = None
        self.n_y_positions = None
        self.n_yaw_positions = None
        self.repeats = None
        self.samples = None
        self.n_ears = None
        self.n_components = None
        if data_array is not None: self.set_dimensions(data_array)

    def get_dimension_index(self, name):
        return self.dimension_order.index(name)

    def get_dimension(self, name):
        if name == 'x': return self.n_x_positions
        if name == 'y': return self.n_y_positions
        if name == 'yaw': return self.n_yaw_positions
        if name == 'repeats': return self.repeats
        if name == 'samples': return self.samples
        if name == 'ears': return self.n_ears
        if name == 'components': return self.n_components

    def set_components(self, value):
        self.n_components = value

    def set_dimensions(self, data_array):
        shape = data_array.shape
        self.n_x_positions = shape[self.get_dimension_index('x')]
        self.n_y_positions = shape[self.get_dimension_index('y')]
        self.n_yaw_positions = shape[self.get_dimension_index('yaw')]
        self.repeats = shape[self.get_dimension_index('repeats')]
        self.samples = shape[self.get_dimension_index('samples')]
        self.n_ears = shape[self.get_dimension_index('ears')]

    def get_position_dimensions(self):
        return self.n_x_positions, self.n_y_positions, self.n_yaw_positions

    def get_n_positions(self):
        dimensions = np.array(self.get_position_dimensions())
        n = np.prod(dimensions)
        return n

    def get_within_position_dimensions(self):
        return self.repeats, self.samples, self.n_ears

    def flatten_data_array(self, data_array):
        new_array = data_array.reshape(-1, *(self.samples, self.n_ears))
        new_array = np.concatenate([new_array[..., 0], new_array[..., 1]], axis=-1)
        return new_array

    def unflatten_transformed(self, transformed, average_repeats=False):
        n_positions = self.get_n_positions()
        repeats = self.repeats
        expected_shape = (n_positions * repeats, self.n_components)
        check_shape(transformed, expected_shape)
        new_shape = self.get_position_dimensions() + (self.repeats, self.n_components)
        new_array = np.reshape(transformed, new_shape)
        repeat_dimension_index = len(self.get_position_dimensions())  # Get the location of the repeat index in current result
        if average_repeats: new_array = np.mean(new_array, axis=repeat_dimension_index)
        return new_array

    def unflatten_array(self, array):
        array = np.copy(array)
        shape = self.get_position_dimensions()
        array = np.reshape(array, shape)
        return array


def create_maps(data_array1, data_array2, ys=None, yaws=None):
    if ys is not None: data_array1 = data_array1[:, ys, :, :, :, :]
    if yaws is not None: data_array1 = data_array1[:, :, yaws, :, :, :]
    means_set1 = np.mean(data_array1, axis=(1, 2, 3))
    mean_set1L = means_set1[:, :, 0]
    mean_set1R = means_set1[:, :, 1]

    # concatenate the two sets
    all = np.concatenate([mean_set1L, mean_set1R], axis=0)
    mn = np.min(all)
    mx = np.max(all)

    if ys is not None: data_array2 = data_array2[:, ys, :, :, :, :]
    if yaws is not None: data_array2 = data_array2[:, :, yaws, :, :, :]
    means_set2 = np.mean(data_array2, axis=(1, 2, 3))
    mean_set2L = means_set2[:, :, 0]
    mean_set2R = means_set2[:, :, 1]

    diffL = mean_set1L - mean_set2L
    diffR = mean_set1R - mean_set2R

    plt.figure()
    plt.subplot(3, 2, 1)
    plt.imshow(mean_set1L)
    plt.clim(mn, mx)
    plt.colorbar()
    plt.title('Set 1 L')
    plt.subplot(3, 2, 2)
    plt.imshow(mean_set1R)
    plt.clim(mn, mx)
    plt.colorbar()
    plt.title('Set 1 R')
    plt.subplot(3, 2, 3)
    plt.imshow(mean_set2L)
    plt.clim(mn, mx)
    plt.colorbar()
    plt.title('Set 2 L')
    plt.subplot(3, 2, 4)
    plt.imshow(mean_set2R)
    plt.clim(mn, mx)
    plt.colorbar()
    plt.title('Set 2 R')
    plt.subplot(3, 2, 5)
    plt.imshow(diffL)
    plt.colorbar()
    plt.title('Diff L')
    plt.subplot(3, 2, 6)
    plt.imshow(diffR)
    plt.colorbar()
    plt.title('Diff R')
    plt.tight_layout()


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


def plot_component_residuals(residuals, group_size=5, max_groups=None, bins=100, cols=2):
    """
    Plots KDEs of residuals for components in groups using a 2D grid layout.
    Parameters:
        residuals: array of shape (n_components, n_samples)
        group_size: how many components to overlay per subplot
        max_groups: maximum number of subplot groups (optional)
        bins: number of histogram bins if hist is used instead of KDE
        cols: number of subplot columns
    """
    residuals = np.copy(residuals)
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
    # This function assumes that the last dimension is the component dimensions
    n = transformed.shape[-1]
    all_residuals = []
    for i in range(n):
        values = transformed[..., i]
        residuals = values - np.mean(values)
        all_residuals.append(residuals)
    all_residuals = np.array(all_residuals)
    sds = np.std(all_residuals, axis=1)
    return all_residuals, sds


def likelihood_matrix(measurements, references, noise_std, return_log=False):
    """
    Compute the likelihood matrix P(measurement_i | reference_j) under
    a diagonal Gaussian model with fixed noise_std per component.

    Parameters:
        measurements: (n, d) array
        references: (m, d) array
        noise_std: (d,) array
        return_log: whether to return log-likelihoods

    Returns:
        likelihoods: (n, m) array
    """
    measurements = np.copy(measurements)
    references = np.copy(references)

    measurement_shape = measurements.shape
    n_dims_measurement = len(measurement_shape)

    references_shape = references.shape
    n_dims_references = len(references_shape)

    internals = {}

    if n_dims_measurement > 2:
        # assume that the last dimension is the component dimension
        # reshape to (n, d)
        all_but_last = measurement_shape[:-1]
        new_rows = np.prod(all_but_last)
        measurements = np.reshape(measurements, (new_rows, -1))
        internals['ms'] = measurements

    if n_dims_references > 2:
        # assume that the last dimension is the component dimension
        # reshape to (m, d)
        all_but_last = references_shape[:-1]
        new_rows = np.prod(all_but_last)
        references = np.reshape(references, (new_rows, -1))
        internals['rf'] = references

    n, d = measurements.shape
    m = references.shape[0]
    var = noise_std ** 2
    var = np.where(var == 0, 1e-10, var)

    # Reshape for broadcasting
    diff = measurements[:, None, :] - references[None, :, :]  # shape: (n, m, d)
    squared_mahalanobis = np.sum((diff ** 2) / var, axis=2)  # shape: (n, m)

    log_coeff = -0.5 * (d * np.log(2 * np.pi) + np.sum(np.log(var)))
    log_likelihoods = log_coeff - 0.5 * squared_mahalanobis
    internals['ll'] = log_likelihoods
    if return_log:
        marginal_likelihoods = logsumexp(log_likelihoods, axis=1) - np.log(log_likelihoods.shape[1])
        return marginal_likelihoods, internals
    else:
        likelihoods = np.exp(log_likelihoods)
        marginal_likelihoods = np.mean(likelihoods, axis=1)
        internals['lh'] = likelihoods
        return marginal_likelihoods, internals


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


def plot_mat_lines(data):
    cmap = cm.get_cmap('viridis', data.shape[1])
    for i in range(data.shape[1]):
        color = cmap(i)
        plt.plot(data[:, i], label=f'Column {i}', color=color)