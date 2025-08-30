import matplotlib
matplotlib.use('TkAgg')

import numpy as np
from matplotlib import pyplot as plt

from library import Read
from library import Reshaper
from pyBat import Components
from library import SmoothnessTools
from library import ProcessTools

## Settings #########################
set_name = 'Set_FlatRep1.pck'
start_sample = 40
end_sample = 125
dynamic_range = 30
n_components = 50
use_transformation = True
#####################################

data_set = Read.read_set(set_name)
data_array = data_set['data_array']

windowed_array = Read.extract_sample_window(data_array, start_sample, end_sample)
windowed_array = ProcessTools.linear2db(windowed_array, dynamic_range)

#%% Assess the windowing
full_averaged = np.mean(data_array, axis=(1, 2 ,3, 5))
windowed_averaged = np.mean(windowed_array, axis=(1, 2 , 3, 5))

plt.figure()
plt.subplot(121)
plt.imshow(full_averaged)
plt.title('Full Averaged Data')
plt.subplot(122)
plt.imshow(windowed_averaged)
plt.title('Selected Averaged Data')
plt.colorbar()
plt.show()

#%% Create helper objects
components = Components.Components(method='pca')
shaper = Reshaper.Reshaper(windowed_array)
shaper.verbose = True

#%% Fit the components and transform the data
fully_flattened_data = shaper.flatten_all(windowed_array)
transformed, reconstructed, correlation = components.fit(fully_flattened_data, n_components=n_components)
n_components = transformed.shape[1]
shaper.set_components(n_components)
transformed = shaper.unflatten_transformed(transformed, average_repeats=True)

#%% Flatten the data for distance calculations
position_flattened = shaper.flatten_position(transformed)
if not use_transformation: position_flattened = shaper.flatten_position(windowed_array)

#%% Calculate the distance matrix along the x dimension
x_distance = SmoothnessTools.distance_matrix(position_flattened, compare_dim=0)
x_distance = np.squeeze(x_distance)
print('x_distance shape:', x_distance.shape)

#%% Calculate the distance matrix along the yaw dimension
yaw_distance = SmoothnessTools.distance_matrix(position_flattened, compare_dim=2)
yaw_distance = np.squeeze(yaw_distance)
print('yaw_distance shape:', yaw_distance.shape)

#%% Get the average distance between two x positions for each yaw position
# and get the average distance between two yaw positions, for each x position
yaw_profiles = SmoothnessTools.diagonal_mean(x_distance)
x_profiles = SmoothnessTools.diagonal_mean(yaw_distance)
print('-' * 10)
print('yaw_profiles shape:', yaw_profiles.shape)
print('x_profiles shape:', x_profiles.shape)

#%% Plot the profiles
yaw_positions = data_set['yaw_positions']
x_positions = data_set['x_positions']

plt.figure()
plt.subplot(211)
SmoothnessTools.plot_profiles(yaw_profiles, labels=yaw_positions, colormap='viridis', marker='.')
plt.title('Yaw Profiles (one line per yaw position)')
plt.subplot(212)
SmoothnessTools.plot_profiles(x_profiles, labels=x_positions, colormap='viridis', marker='.')
plt.title('X Profiles (one line per x position)')
plt.tight_layout()
plt.show()

#%% Plot the distance maps for each yaw position
nr_yaw_positions = len(yaw_positions)
plt.figure(figsize=[8, 8])
vmin = np.min(x_distance)
vmax = np.max(x_distance)
for i in range(nr_yaw_positions):
    distance_map = x_distance[:, :, i]
    plt.subplot(3, 4, i + 1)
    plt.imshow(distance_map, cmap='magma', vmin=vmin, vmax=vmax)
    plt.xticks([])
    plt.yticks([])
    plt.title('Yaw: ' + str(int(yaw_positions[i])))

plt.show()

