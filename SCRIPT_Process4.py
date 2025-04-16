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

flat1 = ProcessTools.flatten_data_array(set1_array_windowed)
flat2 = ProcessTools.flatten_data_array(set2_array_windowed)
all_flat = np.concatenate([flat1, flat2], axis=0)

components = MyComponents.MyComponents(method="pca")
all_transformed, _ = components.fit(all_flat, n_components=n_components)

transformed1, correlation1 = components.project(flat1)
transformed2, correlation2 = components.project(flat2)

transformed1 = ProcessTools.unflatten(transformed1, set1_array_windowed, features=n_components, squeeze=False)
transformed2 = ProcessTools.unflatten(transformed2, set2_array_windowed, features=n_components, squeeze=False)


residuals1 = ProcessTools.get_component_residuals(transformed1)
residuals2 = ProcessTools.get_component_residuals(transformed2)

ProcessTools.plot_component_residual_distributions(residuals1)
ProcessTools.plot_component_residual_distributions(residuals2)

sd1 = np.std(residuals1,axis=1)
sd2 = np.std(residuals2,axis=1)
sds = (sd1 + sd2) / 2


result = ProcessTools.fit_and_plot_linear_model(sd1, sd2)
print(result)


