import numpy
import numpy as np
from matplotlib import pyplot as plt, pyplot

from library import Read
from library import ProcessTools
from library import MyICA


set1 = Read.read('TestA.pck')
set2 = Read.read('TestB.pck')
set1_array = set1['data_array']
set2_array = set2['data_array']



# set1_array[:,:,:,:,0:40,0] = 0
# set2_array[:,:,:,:,0:40,0] = 0
# set1_array[set1_array < 100] = 0
# set2_array[set2_array < 100] = 0
#
# plt.figure()
# plt.plot(set2_array[0, 0, 0, 0, :, 0])
# plt.show()

#%% Average differences before ICA
raw_difference = set1_array - set2_array
raw_difference = np.abs(raw_difference)

raw_difference = np.mean(raw_difference, axis=(2, 3, 4, 5))



#%% Run ICA
flat1 = ProcessTools.flatten_data_array(set1_array)
flat2 = ProcessTools.flatten_data_array(set2_array)
all_flat = np.concatenate([flat1, flat2], axis=0)


n_components = 20
ica = MyICA.MyICA()
all_transformed, _ = ica.fit(all_flat, n_components=n_components)

# To double-check the covariance matrix
cov_matrix = np.cov(all_transformed.T)

transformed1, correlation1 = ica.project(flat1)
transformed2, correlation2 = ica.project(flat2)

transformed1_average = ProcessTools.unflatten(transformed1, set1_array, features=n_components, squeeze=True)
transformed2_average = ProcessTools.unflatten(transformed2, set2_array, features=n_components, squeeze=True)

transformed1_average = np.mean(transformed1_average, axis=1)
transformed2_average = np.mean(transformed2_average, axis=1)


#%%
measurements = transformed1_average * 1.0

msr_given_situation1 = ProcessTools.compute_likelihoods(measurements, transformed1_average)
msr_given_situation2 = ProcessTools.compute_likelihoods(measurements, transformed2_average)

likelihood_msr = (msr_given_situation1 * 0.5) + (msr_given_situation2 * 0.5)

p1 = (msr_given_situation1 * 0.5) / likelihood_msr
p2 = (msr_given_situation2 * 0.5) / likelihood_msr

entropy = -1 * (p1 * np.log2(p1) + p2 * np.log2(p2))
information = 1 - entropy

plt.figure()
plt.subplot(3, 1, 1)
plt.plot(p1)
plt.subplot(3, 1, 2)
plt.plot(p2)
plt.subplot(3, 1, 3)
plt.plot(information)
plt.show()

