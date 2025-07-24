import matplotlib

import library.Reshaper

matplotlib.use('TkAgg')

import numpy as np
from matplotlib import pyplot as plt
from scipy.special import logsumexp

from library import Read
from library import ProcessTools
from pyBat import Components
from library import Smoothn

start_sample = 40
end_sample = 125
n_components = 20
variance_threshold = 0.95
noise_scale = 1.5
empirical = True
method = 'pca'
difference_threshold = 150

for sets in [1,2,3]:
    plt.close('all')
    if sets == 1:
        set1_name = 'TestB1_1.pck'
        set2_name = 'None1.pck'
    if sets == 2:
        set1_name = 'TestD1_1.pck'
        set2_name = 'None1.pck'
    if sets == 3:
        set1_name = 'TestB1_1.pck'
        set2_name = 'TestD1_1.pck'

    set1 = Read.read_set(set1_name)
    set2 = Read.read_set(set2_name)
    set1_array = set1['data_array']
    set2_array = set2['data_array']

    ProcessTools.create_maps(set1_array, set2_array)

    array_differences = np.abs(set1_array - set2_array)
    array_differences = np.mean(array_differences, axis= 3)
    array_differences = np.mean(array_differences, axis= 2)
    array_differences = np.squeeze(array_differences)

    mask = array_differences < difference_threshold
    mask_broadcast = mask[:, None, None, None, :, :]  # shape: (41, 1, 1, 1, 200, 2)

    set1_array = np.where(mask_broadcast, 0, set1_array)
    set2_array = np.where(mask_broadcast, 0, set2_array)

    set1_array_windowed = Read.extract_sample_window(set1_array, start_sample, end_sample)
    set2_array_windowed = Read.extract_sample_window(set2_array, start_sample, end_sample)

    ProcessTools.create_maps(set1_array, set2_array)

    shaper = library.Reshaper.Reshaper(set1_array_windowed)

    flat1 = shaper.flatten_data_array(set1_array_windowed)
    flat2 = shaper.flatten_data_array(set2_array_windowed)

    all_flat = np.concatenate([flat1, flat2], axis=0)

    components = Components.Components(method=method)

    if method == 'pca':
        all_transformed, all_reconstructed, all_correlation = components.fit(all_flat, n_components=n_components)
    else:
        all_transformed, all_reconstructed, all_correlation = components.fit(all_flat, variance_threshold=variance_threshold)
    n_components = all_transformed.shape[1]

    shaper.set_components(n_components)

    transformed1, reconstructed1, correlation1 = components.project_and_invert(flat1)
    transformed2, reconstructed2, correlation2 = components.project_and_invert(flat2)

    transformed1_average = shaper.unflatten_transformed(transformed1, average_repeats=True)
    transformed2_average = shaper.unflatten_transformed(transformed2, average_repeats=True)

    residuals1, sds1 = ProcessTools.get_component_residuals(transformed1)
    residuals2, sds2 = ProcessTools.get_component_residuals(transformed1)
    # Concatenate the residuals to get a single array for both sets
    residuals = np.column_stack((residuals1, residuals2)) * noise_scale
    sds = noise_scale  * (sds1 + sds2) / 2  # Average the standard deviations

    ProcessTools.plot_component_residuals(residuals1)
    ProcessTools.plot_component_residuals(residuals2)

    if not empirical:
        ms1_given_ref1, internals1 = ProcessTools.likelihood_matrix(transformed1_average, transformed1_average, sds, return_log=True)
        ms1_given_ref2, internals2 = ProcessTools.likelihood_matrix(transformed1_average, transformed2_average, sds, return_log=True)
    else:
        ms1_given_ref1, internals1 = ProcessTools.likelihood_matrix_empirical(transformed1_average, transformed1_average, residuals, return_log=True)
        ms1_given_ref2, internals2 = ProcessTools.likelihood_matrix_empirical(transformed1_average, transformed2_average, residuals, return_log=True)

    difference = np.abs(transformed1_average - transformed2_average)
    difference = np.mean(difference, axis=3)  # Average across components
    difference = np.squeeze(difference)

    # Add log priors (log(0.5))
    log_p1 = ms1_given_ref1 + np.log(0.5)
    log_p2 = ms1_given_ref2 + np.log(0.5)

    # Log total evidence P(m_i)
    log_total = logsumexp(np.vstack([log_p1, log_p2]), axis=0)  # shape: (n_measurements,)

    # Posterior probabilities
    posterior_ref1 = np.exp(log_p1 - log_total)
    posterior_ref2 = np.exp(log_p2 - log_total)

    posterior_ref1 = shaper.unflatten_array(posterior_ref1)
    posterior_ref2 = shaper.unflatten_array(posterior_ref2)

    posterior_ref1 = np.squeeze(posterior_ref1)
    posterior_ref2 = np.squeeze(posterior_ref2)

    entropy = -(posterior_ref1 * np.log2(posterior_ref1) + posterior_ref2 * np.log2(posterior_ref2))
    information = 1 - entropy

    plt.figure()
    plt.subplot(311)
    ProcessTools.plot_mat_lines(posterior_ref1)
    plt.legend()
    plt.ylim(0, 1)
    plt.subplot(312)
    ProcessTools.plot_mat_lines(posterior_ref2)
    plt.legend()
    plt.ylim(0, 1)
    plt.subplot(313)
    ProcessTools.plot_mat_lines(information)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()

    x_positions = set1['x_positions']
    yaw_positions = set1['yaw_positions']

    title_suffix = '\nsets ' + set1_name + ' and ' + set2_name

    ProcessTools.plot_matrix(x_positions, yaw_positions, difference, figsize=(5, 7))
    plt.title('Difference between' + title_suffix)
    plt.tight_layout()
    plt.show()

    save_name = set1_name.split('.')[0] + '_' + set2_name.split('.')[0] + '.png'
    ProcessTools.plot_matrix(x_positions, yaw_positions, information, figsize=(5, 7), limits=(0, 1))
    plt.title('Information' + title_suffix)
    plt.tight_layout()
    plt.savefig(save_name)
    plt.show()