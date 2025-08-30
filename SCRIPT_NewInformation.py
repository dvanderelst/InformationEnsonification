import matplotlib
matplotlib.use('TkAgg')


import numpy as np
from matplotlib import pyplot as plt
from scipy.special import logsumexp
from library import Smoothn
from library import Read
from library import ProcessTools
from pyBat import Components
from library import Reshaper

## Settings ######################
start_sample = 40
end_sample = 125
dynamic_range = 50
n_components = 50
JND = 1 #dB
noise_scale = 2
# variance_threshold = 0.95
# noise_scale = 1.5
# empirical = True
# method = 'pca'
# difference_threshold = 150
#################################

set1_name = 'Set_Extend_NoTargetRep1.pck'
set2_name = 'Set_Extend_TargetA1Rep1.pck'

set1 = Read.read_set(set1_name)
set2 = Read.read_set(set2_name)
set1_array = set1['data_array']
set2_array = set2['data_array']

#%% Extract the sample window and scale the data to the dynamic range
ProcessTools.create_maps(set1_array, set2_array)
set1_array_windowed = Read.extract_sample_window(set1_array, start_sample, end_sample)
set2_array_windowed = Read.extract_sample_window(set2_array, start_sample, end_sample)
set1_array_windowed = ProcessTools.linear2db(set1_array_windowed, dynamic_range)
set2_array_windowed = ProcessTools.linear2db(set2_array_windowed, dynamic_range)

# Set data to zero where the difference is below the Just Noticeable Difference (JND)
array_differences = np.abs(set1_array_windowed - set2_array_windowed)
array_differences = np.mean(array_differences, axis=3)
array_differences = np.mean(array_differences, axis=2)
array_differences = np.squeeze(array_differences)

mask = array_differences < JND
mask_broadcast = mask[:, None, None, None, :, :]  # shape: (41, 1, 1, 1, 200, 2)
set1_array_windowed = np.where(mask_broadcast, 0, set1_array_windowed)
set2_array_windowed = np.where(mask_broadcast, 0, set2_array_windowed)
ProcessTools.create_maps(set1_array_windowed, set2_array_windowed)

#%% Create helper objects
components = Components.Components(method='pca')
shaper = Reshaper.Reshaper(set1_array_windowed)
shaper.verbose = True

#%% Fit the components and transform the data
fully_flattened_data1 = shaper.flatten_all(set1_array_windowed)
fully_flattened_data2 = shaper.flatten_all(set2_array_windowed)
all_fully_flattened = np.concatenate([fully_flattened_data1, fully_flattened_data2], axis=0)

transformed, reconstructed, correlation = components.fit(all_fully_flattened, n_components=n_components)
n_components = transformed.shape[1]
shaper.set_components(n_components)

#%% Project each set into the component space
transformed1, reconstructed1, correlation1 = components.project_and_invert(fully_flattened_data1)
transformed2, reconstructed2, correlation2 = components.project_and_invert(fully_flattened_data2)

transformed1_average = shaper.unflatten_transformed(transformed1, average_repeats=True)
transformed2_average = shaper.unflatten_transformed(transformed2, average_repeats=True)

#%% Get the components residuals
# ... as a measures for the noise on each measurement
residuals1, sds1 = ProcessTools.get_component_residuals(transformed1)
residuals2, sds2 = ProcessTools.get_component_residuals(transformed1)
residuals = np.column_stack((residuals1, residuals2)) * noise_scale
#%% Plot the residuals
ProcessTools.plot_component_residuals(residuals1)
ProcessTools.plot_component_residuals(residuals2)

#%% Calculate the likelihood matrices
ms1_given_ref1, internals1 = ProcessTools.likelihood_matrix_empirical(transformed1_average, transformed1_average, residuals, return_log=True)
ms1_given_ref2, internals2 = ProcessTools.likelihood_matrix_empirical(transformed1_average, transformed2_average, residuals, return_log=True)

#%% Calculate the information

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
information = Smoothn.smoothn(information, s=0.25)[0]

#%% Plots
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

array_differences = np.abs(set1_array_windowed - set2_array_windowed)
array_differences = np.mean(array_differences, axis=(3,4,5))
array_differences = np.squeeze(array_differences)

ProcessTools.plot_matrix(x_positions, yaw_positions, array_differences, figsize=(5, 7))
plt.title('Difference between' + title_suffix)
plt.tight_layout()
plt.show()

save_name = set1_name.split('.')[0] + '_' + set2_name.split('.')[0] + '.png'
ProcessTools.plot_matrix(x_positions, yaw_positions, information, figsize=(5, 7), limits=(0, 1))
plt.title('Information' + title_suffix)
plt.tight_layout()
plt.savefig(save_name)
plt.show()

flat_information = information.flatten()
flat_differences = array_differences.flatten()

plt.figure()
plt.plot(flat_differences, flat_information, '.')
plt.tight_layout()
plt.show()