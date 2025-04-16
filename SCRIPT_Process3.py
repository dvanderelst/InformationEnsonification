import matplotlib
matplotlib.use('TkAgg')

import numpy as np
from matplotlib import pyplot as plt
from scipy.special import logsumexp

from library import Read
from library import ProcessTools
from library import MyComponents

plt.close('all')

set1 = Read.read_set('SetA.pck')
set2 = Read.read_set('SetB.pck')
set1_array = set1['data_array']
set2_array = set2['data_array']

start_sample = 50
end_sample = 100
index_to_plot = 30
n_components = 50


set1_array_windowed = Read.extract_sample_window(set1_array, start_sample, end_sample)
set2_array_windowed  = Read.extract_sample_window(set2_array, start_sample, end_sample)
#set1_array_windowed = Read.normalize_array(set1_array_windowed)
#set2_array_windowed = Read.normalize_array(set2_array_windowed)

difference = set1_array - set2_array
difference = np.mean(difference, axis=(1, 2, 3, 5))

difference_windowed = set1_array_windowed - set2_array_windowed
difference_windowed = np.mean(difference_windowed, axis=(1, 2, 3, 5))

plt.figure()
plt.subplot(2, 1, 1)
plt.imshow(difference, cmap='jet')
plt.title('difference')
plt.colorbar()
plt.subplot(2, 1, 2)
plt.imshow(difference_windowed, cmap='jet')
plt.title('difference, windowed')
plt.colorbar()
plt.show()

plot_data1_L, plot_data1_R = Read.get_repeats(set1_array_windowed, linear_index=index_to_plot)
plot_data2_L, plot_data2_R = Read.get_repeats(set2_array_windowed, linear_index=index_to_plot)

plt.figure()
plt.subplot(2, 1, 1)
plt.plot(plot_data1_L, color='blue', alpha=0.5, label='Set1')
plt.plot(plot_data2_L, color='red', alpha=0.5, label='Set2')
plt.title('Left')
plt.subplot(2, 1, 2)
plt.plot(plot_data1_R, color='blue', alpha=0.5, label='Set1')
plt.plot(plot_data2_R, color='red', alpha=0.5, label='Set2')
plt.title('Right')
plt.show()

#%% Run ICA



flat1 = ProcessTools.flatten_data_array(set1_array_windowed)
flat2 = ProcessTools.flatten_data_array(set2_array_windowed)
all_flat = np.concatenate([flat1, flat2], axis=0)
all_flat_features = all_flat.shape[1]


components = MyComponents.MyComponents(method="pca")
all_transformed, _ = components.fit(all_flat, n_components=n_components)

transformed1, reconstructed1, correlation1 = components.project_and_invert(flat1)
transformed2, reconstructed2, correlation2 = components.project_and_invert(flat2)

reconstructed1_average = ProcessTools.unflatten(reconstructed1, set1_array_windowed, features=all_flat_features, squeeze=True)
reconstructed2_average = ProcessTools.unflatten(reconstructed2, set2_array_windowed, features=all_flat_features, squeeze=True)

reconstructed1_average = np.mean(reconstructed1_average, axis=1)
reconstructed2_average = np.mean(reconstructed2_average, axis=1)

measurements = reconstructed1_average * 1.0

plt.figure()
plt.subplot(2, 2, 1)
plt.imshow(reconstructed1_average, cmap='jet')
plt.colorbar()
plt.subplot(2, 2, 2)
plt.imshow(reconstructed2_average, cmap='jet')
plt.colorbar()
plt.subplot(2, 2, 3)
plt.imshow(reconstructed1_average - reconstructed2_average, cmap='jet')
plt.colorbar()
plt.show()

plt.figure()
plt.hist(reconstructed1[:, 10], bins=50)
plt.show()

log_p_s1 = ProcessTools.gaussian_likelihood(measurements, reconstructed1, return_log=True, set_var=10)
log_p_s2 = ProcessTools.gaussian_likelihood(measurements, reconstructed2, return_log=True, set_var=10)

log_p1 = log_p_s1 + np.log(0.5)
log_p2 = log_p_s2 + np.log(0.5)

# Compute log total likelihood using log-sum-exp for stability
log_total = logsumexp(np.vstack([log_p1, log_p2]), axis=0)

# Compute posterior probabilities in log-space, then exponentiate
posterior1 = np.exp(log_p1 - log_total)
posterior2 = np.exp(log_p2 - log_total)

posterior1 = np.clip(posterior1, 1e-12, 1)
posterior2 = np.clip(posterior2, 1e-12, 1)

entropy = -((posterior1 * np.log2(posterior1)) + (posterior2 * np.log2(posterior2)))
information = 1 - entropy

plt.figure()
plt.subplot(3, 1, 1)
plt.title(f'number of components: {n_components}')
plt.plot(posterior1)
plt.ylim([0, 1])
plt.subplot(3, 1, 2)
plt.plot(posterior2)
plt.plot(1 - posterior1)  # sanity check
plt.ylim([0, 1])
plt.subplot(3, 1, 3)
plt.plot(information)
plt.ylim([0, 1])
plt.show()
