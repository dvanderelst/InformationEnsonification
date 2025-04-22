import matplotlib

matplotlib.use('TkAgg')

import numpy as np
from matplotlib import pyplot as plt
from scipy.special import logsumexp

from library import Read
from library import ProcessTools
from library import MyComponents

plt.close('all')

set1 = Read.read_set('SetC.pck')
set2 = Read.read_set('SetD.pck')
set1_array = set1['data_array']
set2_array = set2['data_array']

start_sample = 50
end_sample = 100
n_components = 30
sd_scale = 1.5

ProcessTools.create_maps(set1_array, set2_array, yaws=[0, 1, 2, 3, 4])

# %%
set1_array_windowed = Read.extract_sample_window(set1_array, start_sample, end_sample)
set2_array_windowed = Read.extract_sample_window(set2_array, start_sample, end_sample)

# Use this to insert noise to test the reshaping throughout the script
#set1_array_windowed[25, 0, 4, :, :, :] = set2_array_windowed[25, 0, 4, :, :, :]

shaper = ProcessTools.Reshaper(set1_array_windowed)
shaper.set_components(n_components)

flat1 = shaper.flatten_data_array(set1_array_windowed)
flat2 = shaper.flatten_data_array(set2_array_windowed)

all_flat = np.concatenate([flat1, flat2], axis=0)

components = MyComponents.MyComponents(method="pca")
all_transformed, _ = components.fit(all_flat, n_components=n_components)

transformed1, correlation1 = components.project(flat1)
transformed2, correlation2 = components.project(flat2)

transformed1_average = shaper.unflatten_transformed(transformed1, average_repeats=True)
transformed2_average = shaper.unflatten_transformed(transformed2, average_repeats=True)

residuals1, sds1 = ProcessTools.get_component_residuals(transformed1)
residuals2, sds2 = ProcessTools.get_component_residuals(transformed2)
sds = (sds1 + sds2) / 2
sds = sds * sd_scale

# ProcessTools.plot_component_residuals(residuals1)
# ProcessTools.plot_component_residuals(residuals2)
# result = ProcessTools.fit_and_plot_linear_model(sds1, sds2)

ms1_given_ref1, internals1 = ProcessTools.likelihood_matrix(transformed1_average, transformed1_average, sds, return_log=True)
ms1_given_ref2, internals2 = ProcessTools.likelihood_matrix(transformed1_average, transformed2_average, sds, return_log=True)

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

plt.figure()
plt.imshow(information, aspect='auto', cmap='viridis')
plt.show()
