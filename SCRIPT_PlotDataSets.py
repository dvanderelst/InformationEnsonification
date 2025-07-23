import numpy as np
import matplotlib.pyplot as plt
from library import Read
from pyBat import FileOperations

# List of dataset filenames
set_names = [
    'Set_Basic.pck'
]

x_step_size = 1
yaw_step_size = 1
start_index = 0
show_individual_traces = False  # Toggle to False to skip bottom plots

# Read and preprocess all datasets
sets = []
means = []
basenames = []

for name in set_names:
    data = Read.read_set(name)
    print(name)
    print('nr x positions:', len(data['x_positions']))
    print('nr y positions:', len(data['y_positions']))
    print('nr yaw positions:', len(data['yaw_positions']))

    data_array = data['data_array'][:, :, :, :, start_index:, :]
    mean_data = np.mean(data_array, axis=(1, 3))
    sets.append(data_array)
    means.append(mean_data)
    basenames.append(name.split('.')[0])

nr_x_positions = sets[0].shape[0]     # x axis
nr_yaw_positions = sets[0].shape[2]   # yaw axis

FileOperations.create_folder('plots', remove_first=True)

for i in range(0, nr_x_positions, x_step_size):
    for j in range(0, nr_yaw_positions, yaw_step_size):

        if show_individual_traces:
            fig, axs = plt.subplots(2, 2, figsize=(12, 12))
            axs = axs.flatten()
        else:
            fig, axs = plt.subplots(1, 2, figsize=(12, 6))

        # Left Means
        for idx, mean_data in enumerate(means):
            left = mean_data[i, j, :, 0] - np.min(mean_data[i, j, :, 0])
            axs[0].plot(left, label=f'{basenames[idx]} left')
        axs[0].set_ylim(0, 3000)
        axs[0].set_title('Left Means')
        axs[0].legend()

        # Right Means
        for idx, mean_data in enumerate(means):
            right = mean_data[i, j, :, 1] - np.min(mean_data[i, j, :, 1])
            axs[1].plot(right, label=f'{basenames[idx]} right')
        axs[1].set_ylim(0, 3000)
        axs[1].set_title('Right Means')
        axs[1].legend()

        if show_individual_traces:
            # Individual Left Measurements
            for idx, data in enumerate(sets):
                lefts = np.transpose(data[i, 0, j, :, :, 0])
                lefts -= np.min(lefts)
                axs[2].plot(lefts, label=f'{basenames[idx]} left')
            axs[2].set_ylim(0, 3000)
            axs[2].set_title('Individual Left Measurements')
            axs[2].legend()

            # Individual Right Measurements
            for idx, data in enumerate(sets):
                rights = np.transpose(data[i, 0, j, :, :, 1])
                rights -= np.min(rights)
                axs[3].plot(rights, label=f'{basenames[idx]} right')
            axs[3].set_ylim(0, 3000)
            axs[3].set_title('Individual Right Measurements')
            axs[3].legend()

        plt.tight_layout()
        file_name = f'plots/comparison_{i}_{j}.png'
        print(file_name)
        plt.savefig(file_name)
        plt.close()

# Optional: Compare noise distributions of first set to others
# base_array = sets[0]
# for idx in range(1, len(sets)):
#     diff = np.abs(base_array - sets[idx])
#     flat = diff.flatten()
#
#     plt.figure(figsize=(10, 5))
#     bins = np.linspace(0, 750, 100)
#     plt.subplot(1, 2, 1)
#     plt.hist(flat, alpha=0.25, bins=bins, label=f'{basenames[0]} vs {basenames[idx]}')
#     plt.title('Noise distribution')
#     plt.legend()
#
#     plt.subplot(1, 2, 2)
#     plt.hist(flat, bins=bins, cumulative=True, density=True, alpha=0.25, label=f'{basenames[0]} vs {basenames[idx]}')
#     plt.title('Cumulative distribution')
#     plt.legend()
#     plt.show()
#
#     # Print percentiles
#     pctls = [50, 90, 95, 99, 100]
#     perc = np.percentile(flat, pctls)
#     for p, val in zip(pctls, perc):
#         print(f'{p}th percentile for {basenames[0]} vs {basenames[idx]}: {val:.2f}')
