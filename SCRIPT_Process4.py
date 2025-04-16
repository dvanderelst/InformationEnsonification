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
n_components = 30


set1_array_windowed = Read.extract_sample_window(set1_array, start_sample, end_sample)
set2_array_windowed  = Read.extract_sample_window(set2_array, start_sample, end_sample)

flat1 = ProcessTools.flatten_data_array(set1_array_windowed)
flat2 = ProcessTools.flatten_data_array(set2_array_windowed)
all_flat = np.concatenate([flat1, flat2], axis=0)

components = MyComponents.MyComponents(method="pca")
all_transformed, _ = components.fit(all_flat, n_components=n_components)

transformed1, correlation1 = components.project(flat1)
transformed2, correlation2 = components.project(flat2)

transformed1 = ProcessTools.unflatten(transformed1, set1_array_windowed, features=n_components, squeeze=False)
transformed2 = ProcessTools.unflatten(transformed2, set2_array_windowed, features=n_components, squeeze=False)

transformed1_average = np.mean(transformed1, axis=(1,2,3,5))
transformed2_average = np.mean(transformed2, axis=(1,2,3,5))

transformed1_squeeze = np.squeeze(transformed1)
transformed2_squeeze = np.squeeze(transformed2)


residuals1 = ProcessTools.get_component_residuals(transformed1)
residuals2 = ProcessTools.get_component_residuals(transformed2)

ProcessTools.plot_component_residuals(residuals1)
ProcessTools.plot_component_residuals(residuals2)

sd1 = np.std(residuals1,axis=1)
sd2 = np.std(residuals2,axis=1)
sds = (sd1 + sd2) / 2

sds = sds * 10

result = ProcessTools.fit_and_plot_linear_model(sd1, sd2)
print(result)

_,  ms1_given_ref1 = ProcessTools.likelihood_matrix(transformed1_average, transformed1_average, sds, return_log=True)
_, ms1_given_ref2 = ProcessTools.likelihood_matrix(transformed1_average, transformed2_average, sds, return_log=True)


# Add log priors (log(0.5))
log_p1 = ms1_given_ref1 + np.log(0.5)
log_p2 = ms1_given_ref2 + np.log(0.5)

# Log total evidence P(m_i)
log_total = logsumexp(np.vstack([log_p1, log_p2]), axis=0)  # shape: (n_measurements,)

# Posterior probabilities
posterior_ref1 = np.exp(log_p1 - log_total)
posterior_ref2 = np.exp(log_p2 - log_total)

entropy = -(posterior_ref1 * np.log2(posterior_ref1) + posterior_ref2 * np.log2(posterior_ref2))
information = 1 - entropy
plt.figure()
plt.subplot(311)
plt.plot(posterior_ref1)
plt.subplot(312)
plt.plot(posterior_ref2)
plt.subplot(313)
plt.plot(information)
plt.tight_layout()
plt.show()

#
# log_p1 = log_p_s1 + np.log(0.5)
# log_p2 = log_p_s2 + np.log(0.5)
#
# # Compute log total likelihood using log-sum-exp for stability
# log_total = logsumexp(np.vstack([log_p1, log_p2]), axis=0)
#
# # Compute posterior probabilities in log-space, then exponentiate
# posterior1 = np.exp(log_p1 - log_total)
# posterior2 = np.exp(log_p2 - log_total)
#
# posterior1 = np.clip(posterior1, 1e-12, 1)
# posterior2 = np.clip(posterior2, 1e-12, 1)
#
# plt.figure()
# plt.plot(posterior1, label='posterior1')
# plt.plot(posterior2, label='posterior2')
# plt.show()