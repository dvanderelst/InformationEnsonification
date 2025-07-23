import matplotlib
# matplotlib.use('TkAgg')

import numpy as np
from matplotlib import pyplot as plt
from library import Read
from library import Smoothness

set_name = 'Set_TargetA1Rep1.pck'
data_set = Read.read_set(set_name)
data_array = data_set['data_array']
print('data_array shape:', data_array.shape)

full_averaged = np.mean(data_array, axis=(1, 2 ,3, 5))
data_array = data_array[:, :, :, :, 30:100, :]  # Select the first repeat
selected_averaged = np.mean(data_array, axis=(1, 2 ,3, 5))

plt.figure()
plt.subplot(211)
plt.imshow(full_averaged)
plt.title('Full Averaged Data')
plt.subplot(212)
plt.imshow(selected_averaged)
plt.title('Selected Averaged Data')
plt.show()

flattened = Smoothness.flatten_dims(data_array, data_dims=[4, 5], repeat_dim=3)
print('flattened shape:', flattened.shape)
print('-' * 10)

# Calculate the distance matrix along the x dimension
x_distance = Smoothness.distance_matrix(flattened, compare_dim=0)
x_distance = np.squeeze(x_distance)
print('x_distance shape:', x_distance.shape)
# Calculate the distance matrix along the yaw dimension
yaw_distance = Smoothness.distance_matrix(flattened, compare_dim=2)
yaw_distance = np.squeeze(yaw_distance)
print('yaw_distance shape:', yaw_distance.shape)

# Get the average distance between two x positions, for each yaw position
# and get the average distance between two yaw positions, for each x position
yaw_profiles = Smoothness.diagonal_mean(x_distance)
x_profiles = Smoothness.diagonal_mean(yaw_distance)
print('-' * 10)
print('yaw_profiles shape:', yaw_profiles.shape)
print('x_profiles shape:', x_profiles.shape)


yaw_positions = data_set['yaw_positions']
x_positions = data_set['x_positions']


plt.figure()
plt.subplot(211)
Smoothness.plot_profiles(yaw_profiles, labels=yaw_positions, colormap='viridis')
plt.title('Yaw Profiles (one line per yaw position)')
plt.subplot(212)
Smoothness.plot_profiles(x_profiles, labels=x_positions, colormap='viridis')
plt.title('X Profiles (one line per x position)')
plt.tight_layout()
plt.show()

nr_yaw_positions = len(yaw_positions)
plt.figure(figsize=[8, 8])
for i in range(nr_yaw_positions):
    distance_map = x_distance[:, :, i]
    plt.subplot(3, 4, i + 1)
    plt.imshow(distance_map, cmap='hot')
    plt.xticks([])
    plt.yticks([])
    plt.title('Yaw: ' + str(yaw_positions[i]))

plt.show()



# means = np.squeeze(means)
#
# print('means shape:', means.shape)
#
# plt.figure()
# plt.imshow(means)
# plt.show()
#
# yaw_positions = data_set['yaw_positions']
# x_positions = data_set['x_positions']
#
# plt.figure()
# Smoothness.labelled_lines(means, labels=x_positions, colormap='hot')
# plt.show()
#
# # nr_yaw_positions = len(yaw_positions)
# # plt.figure(figsize=[8, 8])
# # for i in range(nr_yaw_positions):
# #     distance_map = distance[:, :, 0, i]
# #     plt.subplot(3, 4, i + 1)
# #     plt.imshow(distance_map, cmap='hot')
# #     plt.xticks([])
# #     plt.yticks([])
# #
# # plt.show()
