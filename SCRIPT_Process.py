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

#%% Average differences before ICA
raw_difference = set1_array - set2_array
raw_difference = np.abs(raw_difference)

raw_difference = np.mean(raw_difference, axis=(2, 3, 4, 5))

#%% Run ICA
flat1 = ProcessTools.flatten_data_array(set1_array)
flat2 = ProcessTools.flatten_data_array(set2_array)
all_flat = np.concatenate([flat1, flat2], axis=0)

ica = MyICA.MyICA()
all_transformed, _ = ica.fit(all_flat, n_components=20)
transformed1, correlation1 = ica.project(flat1)
transformed2, correlation2 = ica.project(flat2)

plt.figure()
plt.hist(transformed1[:,0])
plt.hist(transformed1[:,1])
plt.show()

#%% Average differences after ICA
ica_difference = transformed1 - transformed2
ica_difference = np.abs(ica_difference)
ica_difference = np.mean(ica_difference, axis=(1))
ica_difference = ProcessTools.unflatten(ica_difference, set1_array)
ica_difference = np.squeeze(ica_difference)
ica_difference = np.mean(ica_difference, axis=(1))

plt.figure()
plt.subplot(2, 1, 1)
plt.plot(raw_difference)
plt.subplot(2, 1, 2)
plt.plot(ica_difference)
plt.show()

#%%
measurements = transformed1 * 1.0

msr_given_situation1 = ProcessTools.compute_likelihoods(measurements, transformed1)
msr_given_situation2 = ProcessTools.compute_likelihoods(measurements, transformed2)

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
