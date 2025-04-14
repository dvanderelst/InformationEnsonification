import pickle
import os
import numpy as np
from library import Settings
from natsort import natsorted


def select_x_positions(data, lower, upper):
    x_positions = data['x_positions'].copy()
    data_array = data['data_array'].copy()
    selected = (x_positions >= lower) * (x_positions <= upper)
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


def files_with_substring(directory, substring):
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
    files = files_with_substring(directory, substring)
    all_sets = []
    for file in files:
        data = read(file, directory, min_x, max_x)
        all_sets.append(data)
    if verbose: print(f"{substring}: Read {len(all_sets)} files.")
    return all_sets


def read(filename, directory='data', min_x=-1000, max_x=1000):
    if not filename.endswith('.pck'): filename += '.pck'
    file_path = os.path.join(directory, filename)
    try:
        with open(file_path, 'rb') as file:
            data = pickle.load(file)
            print(data['data_array'].shape)
            data = select_x_positions(data, lower=min_x, upper=max_x)
            print(file_path, data['description'])

            factor = Settings.left_channel_correction
            roll = Settings.left_channel_roll
            data_array = data['data_array']
            print(data_array.shape)
            data_array = data_array.astype(float)

            data_array = data_array.copy()
            channel0 = data_array[:, :, :, :, :, 0]
            channel0 = channel0 * factor
            channel0 = np.roll(channel0, roll , axis=4)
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
