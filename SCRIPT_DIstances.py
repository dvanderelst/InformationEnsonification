import numpy as np
import matplotlib.pyplot as plt
from library import Read
from pyBat import FileOperations


def distance_matrix(array):
    shape_x, shape_y, vec_len = array.shape
    max_dx = shape_x - 1
    max_dy = shape_y - 1

    avg_matrix = np.full((max_dx + 1, max_dy + 1), np.nan)
    count_matrix = np.zeros((max_dx + 1, max_dy + 1), dtype=int)

    for dx in range(max_dx + 1):
        for dy in range(max_dy + 1):
            distances = []
            for i in range(shape_x - dx):
                for j in range(shape_y - dy):
                    v1 = array[i, j]
                    v2 = array[i + dx, j + dy]
                    dist = np.linalg.norm(v1 - v2)
                    distances.append(dist)

            if distances:
                avg_matrix[dx, dy] = np.mean(distances)
                count_matrix[dx, dy] = len(distances)

    return avg_matrix, count_matrix


# List of dataset filenames
set_name = 'Set_Basic.pck'


start_sample = 35
end_sample = 125

data = Read.read_set(set_name)
data_array = data['data_array']
data_array = data_array[:, :, :, :, start_sample:end_sample, :]
data_array = np.mean(data_array, axis=3)
left = data_array[:, :, :, :, 0]
right = data_array[:, :, :, :, 1]
concatenated = np.concatenate((left, right), axis=3)
concatenated = np.squeeze(concatenated)
# data_array[x_index, y_index, yaw_index, i, :, :]

dist,counts = distance_matrix(concatenated)

plt.figure()
plt.matshow(dist, cmap='jet')
plt.colorbar()
plt.show()

plt.figure()
plt.matshow(counts, cmap='jet')
plt.colorbar()
plt.show()