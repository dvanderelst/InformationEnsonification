import pickle
import os
import numpy as np
from library import Settings
from natsort import natsorted


def get_repeats(set_array, linear_index=None, x_index=None, y_index=None, yaw_index=None):
    if linear_index is not None:
        # Convert linear index to multidimensional indices using the first 3 of set_array
        x_index = linear_index // (set_array.shape[1] * set_array.shape[2])
        y_index = (linear_index // set_array.shape[2]) % set_array.shape[1]
        yaw_index = linear_index % set_array.shape[2]
    selected1 = set_array[x_index, y_index, yaw_index, :, :, 0]
    selected2 = set_array[x_index, y_index, yaw_index, :, :, 1]
    # Rotate for easy plotting
    selected1 = selected1.T
    selected2 = selected2.T
    return selected1, selected2


def extract_sample_window(set_array, lower=None, upper=None):
    set_array = set_array.copy()
    samples = set_array.shape[4]
    if lower is None: lower = 0
    if upper is None: upper = samples
    if lower < 0: lower = 0
    if upper > samples: upper = samples
    if lower > upper: lower, upper = upper, lower
    n_dims = len(set_array.shape)
    if n_dims == 6:
        set_array = set_array[:, :, :, :, lower:upper, :]
        return set_array
    if n_dims == 5:
        set_array = set_array[:, :, :, lower:upper, :]
        return set_array


def extract_x_window(data, lower=None, upper=None):
    data = data.copy()
    x_positions = data['x_positions'].copy()
    data_array = data['data_array'].copy()
    if lower is None: lower = np.min(x_positions)
    if upper is None: upper = np.max(x_positions)
    selected = (x_positions >= lower) * (x_positions <= upper)
    n_dims = len(data_array.shape)
    if n_dims == 6:
        data_array = data_array[selected, :, :, :, :, :]
    if n_dims == 5:
        data_array = data_array[selected, :, :, :, :]
    x_positions = x_positions[selected]
    new_data = data.copy()
    new_data['data_array'] = data_array
    new_data['x_positions'] = x_positions
    new_data = calculate_viz_coords(new_data)
    return new_data


def calculate_edges(coords):
    if len(coords) == 1:
        return np.array([coords[0] - 1, coords[0], coords[0] + 1])
    edges = np.zeros(len(coords) + 1)
    edges[1:-1] = (coords[1:] + coords[:-1]) / 2
    edges[0] = coords[0] - (coords[1] - coords[0]) / 2
    edges[-1] = coords[-1] + (coords[-1] - coords[-2]) / 2
    return edges


def calculate_viz_coords(data):
    x_viz = data['x_positions'] - np.min(data['x_positions'])
    y_viz = data['y_positions']
    x_viz = x_viz.copy()
    y_viz = y_viz.copy()
    # calculate edges
    data['x_viz'] = calculate_edges(x_viz)
    data['y_viz'] = calculate_edges(y_viz)
    return data


def get_files_with_substring(directory, substring):
    try:
        files = os.listdir(directory)
        matching_files = [file for file in files if substring in file]
        sorted_files = natsorted(matching_files)
        return sorted_files
    except FileNotFoundError:
        print(f"Error: The directory '{directory}' was not found.")
        return []
    except PermissionError:
        print(f"Error: Permission denied for directory '{directory}'.")
        return []


def read_sets(substring, directory='data', min_x=-10000, max_x=1000, verbose=False):
    '''
    This returns a list dictionaries, one per data set
    It allows to select a range of X positions (along the track)
    '''
    files = get_files_with_substring(directory, substring)
    all_sets = []
    for file in files:
        data = read_set(file, directory, min_x, max_x)
        all_sets.append(data)
    if verbose: print(f"{substring}: Read {len(all_sets)} files.")
    return all_sets


def read_set(filename, directory='data', min_x=-1000, max_x=1000):
    if not filename.endswith('.pck'): filename += '.pck'
    file_path = os.path.join(directory, filename)
    try:
        with open(file_path, 'rb') as file:
            data = pickle.load(file)
            data = extract_x_window(data, lower=min_x, upper=max_x)
            print(file_path, data['description'])

            factor = Settings.left_channel_correction
            roll = Settings.left_channel_roll
            data_array = data['data_array']
            data_array = data_array.astype(float)

            data_array = data_array.copy()
            channel0 = data_array[:, :, :, :, :, 0]
            channel0 = channel0 * factor
            channel0 = np.roll(channel0, roll, axis=4)
            data_array[:, :, :, :, :, 0] = channel0

            # Average across repeats
            mean = np.mean(data_array, axis=3)
            mean = np.squeeze(mean)

            data['data_array'] = data_array
            data['mean'] = mean
            data['filename'] = filename

        return data
    except FileNotFoundError:
        print(f"File {filename} not found in directory {directory}.")
    except pickle.UnpicklingError:
        print(f"Error unpickling file {filename}.")
    except Exception as e:
        print(f"An error occurred: {e}")

# def normalize_array(set_array):
#     # make a copy of the array
#     set_array = set_array.copy()
#     nr_x_positions = set_array.shape[0]
#     nr_y_positions = set_array.shape[1]
#     nr_yaw_positions = set_array.shape[2]
#     repeats = set_array.shape[3]
#
#     for i in range(nr_x_positions):
#         for j in range(nr_y_positions):
#             for k in range(nr_yaw_positions):
#                 for r in range(repeats):
#                     selected1  = set_array[i, j, k, r, :, 0]
#                     selected2 = set_array[i, j, k, r, :, 1]
#
#
#
#                     selected1 = selected1 - np.min(selected1)
#                     selected2 = selected2 - np.min(selected2)
#
#                     #selected1 = selected1 / np.max(selected1)
#                     #selected2 = selected2 / np.max(selected2)
#                     #     selected2[selected2 < noise_floor] = noise_floor
#
#                     set_array[i, j, k, r, :, 0] = selected1
#                     set_array[i, j, k, r, :, 1] = selected2
#
#     return set_array
