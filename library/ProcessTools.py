import numpy as np
from matplotlib import pyplot as plt

import numpy as np
from scipy.stats import norm
from scipy.stats import gaussian_kde

from scipy.stats import multivariate_normal

import numpy as np
from scipy.stats import gaussian_kde


def compute_likelihoods(data_matrix, reference_matrix):
    """
    Compute the likelihood of each row in `data_matrix` under a multivariate
    Gaussian with:

    - Mean estimated from `reference_matrix`
    - Identity covariance matrix (σ² = 1 for all features, no covariances)

    Assumes: data has already been whitened (e.g., by ICA or standardization).
    """

    # Estimate only the mean from the reference matrix
    mu = np.mean(reference_matrix, axis=0)  # shape: (d,)

    # Center the data
    diff = data_matrix - mu  # shape: (n_data, d)

    # Identity covariance: use squared Euclidean norm
    norms_squared = np.sum(diff ** 2, axis=1)

    # Compute likelihood under standard multivariate normal with μ = mu, Σ = I
    d = data_matrix.shape[1]
    coeff = (2 * np.pi) ** (-d / 2)
    likelihoods = coeff * np.exp(-0.5 * norms_squared)

    return likelihoods  # shape: (n_data,)

# def compute_likelihoods(data_matrix, reference_matrix, kde=False, bw_method='scott'):
#     """
#     Compute the likelihood of each row in `data_matrix` under a distribution
#     estimated from `reference_matrix`.
#
#     If kde == False:
#         - Assume diagonal multivariate Gaussian
#         - Mean and variance estimated from reference_matrix
#         - Covariances are assumed zero (independent dimensions)
#
#     If kde == True:
#         - Use multivariate KDE with Gaussian kernel
#         - Bandwidth selected by `bw_method` ('scott', 'silverman', or float)
#     """
#
#     if kde:
#         # KDE expects shape (d, n_samples), hence the transpose
#         kde_model = gaussian_kde(reference_matrix.T, bw_method=bw_method)
#         likelihoods = kde_model.evaluate(data_matrix.T)  # shape: (n_data,)
#         return likelihoods
#
#     else:
#         # Estimate mean and per-dimension variance
#         mu = np.mean(reference_matrix, axis=0)           # shape: (d,)
#         var = np.var(reference_matrix, axis=0, ddof=1)    # shape: (d,)
#         var = np.where(var == 0, 1e-10, var)          # avoid divide-by-zero
#         print(var)
#
#         # Center data
#         diff = data_matrix - mu                           # shape: (n_data, d)
#
#         # Diagonal Gaussian likelihood
#         d = data_matrix.shape[1]
#         coeff = 1.0 / np.sqrt((2 * np.pi) ** d * np.prod(var))
#         exponent = -0.5 * np.sum((diff ** 2) / var, axis=1)
#         likelihoods = coeff * np.exp(exponent)            # shape: (n_data,)
#
#         return likelihoods



# def compute_likelihoods_from_reference(reference_matrix, data_matrix):
#     # Estimate mean and covariance from reference data
#     mean = np.mean(reference_matrix, axis=0)
#     cov = np.cov(reference_matrix, rowvar=False)  # shape: (d, d)
#     # Regularize in case of singular covariance
#     cov += np.eye(cov.shape[0]) * 1e-6
#     # Multivariate normal
#     mvn = multivariate_normal(mean=mean, cov=cov)
#     # Evaluate likelihood for each data row
#     return mvn.pdf(data_matrix)  # shape: (n_data,)
#
# def compute_likelihood(ref, values):
#     likelihoods = norm.pdf(values, loc=ref, scale=1)
#     likelihood = np.prod(likelihoods)
#     return likelihood
#
# def compute_likelihoods(reference_matrix, data_matrix):
#     # result[i, j] = P(data row j | reference row i)
#     # Shapes
#     r_rows, d_rows = reference_matrix.shape[0], data_matrix.shape[0]
#     # Expand dims for broadcasting:
#     # reference_matrix: (r_rows, 1, dim)
#     # data_matrix: (1, d_rows, dim)
#     ref_exp = reference_matrix[:, np.newaxis, :]  # (r, 1, d)
#     data_exp = data_matrix[np.newaxis, :, :]      # (1, d, d)
#     # Compute norm.pdf for each pair
#     likelihoods = norm.pdf(data_exp, loc=ref_exp, scale=1)  # (r, d, dim)
#     # Product over dimensions
#     result = np.prod(likelihoods, axis=2)  # shape: (r, d)
#     return result
#
# # def compute_likelihoods(reference_matrix, data_matrix):
# #     reference_rows = reference_matrix.shape[0]
# #     data_rows = data_matrix.shape[0]
# #     result = np.zeros((reference_rows, data_rows))
# #     for i in range(reference_rows):
# #         for j in range(data_rows):
# #             likelihood = compute_likelihood(reference_matrix[i], data_matrix[j])
# #             result[i, j] = likelihood
# #     return result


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


def make_test_matrix(reference_array, mode='row'):
    """
    Creates a test matrix with the same shape as `reference_array`.

    Parameters:
        reference_array : np.ndarray
            A reference array to copy shape from.
        mode : str
            'row' → value is the index along axis 0 (same for all other dims)
            'col' → value is the index along axis 1 (same for all other dims)

    Returns:
        test_matrix : np.ndarray with same shape as reference_array
    """
    shape = reference_array.shape
    if mode == 'row':
        indices = np.arange(shape[0])  # (61,)
        values = indices[:, None, None, None, None, None]
        test_matrix = np.broadcast_to(values, shape)
    elif mode == 'col':
        indices = np.arange(shape[1])  # (4,)
        values = indices[None, :, None, None, None, None]
        test_matrix = np.broadcast_to(values, shape)
    else:
        raise ValueError("mode must be 'row' or 'col'")

    return test_matrix
