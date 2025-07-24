import numpy as np

def check_shape(array, expected_shape):
    if array.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {array.shape}")

class Reshaper:
    def __init__(self, data_array=None, verbose=False):
        self.verbose = verbose
        self.dimension_order = ['x', 'y', 'yaw', 'repeats', 'samples', 'ears']
        self.n_x_positions = None
        self.n_y_positions = None
        self.n_yaw_positions = None
        self.repeats = None
        self.samples = None
        self.n_ears = None
        self.n_components = None
        if data_array is not None: self.set_dimensions(data_array)

    def _log(self, msg):
        if self.verbose: print(f"[Reshaper Info] {msg}")

    def _dim_summary(self):
        names = {
            'x': self.n_x_positions,
            'y': self.n_y_positions,
            'yaw': self.n_yaw_positions,
            'repeats': self.repeats,
            'samples': self.samples,
            'ears': self.n_ears
        }
        return ', '.join(f"{k}={v}" for k, v in names.items())

    def _log_shape_change(self, func, input_shape, output_shape, meaning=''):
        if not self.verbose: return

        HEADER_COLOR = "\033[95m"  # Magenta
        SHAPE_COLOR = "\033[94m"  # Blue
        DIM_COLOR = "\033[96m"  # Cyan
        MEANING_COLOR = "\033[93m"  # Yellow
        RESET = "\033[0m"

        self._log(f"{HEADER_COLOR}[{func}]{RESET} {SHAPE_COLOR}Input: {input_shape} → Output: {output_shape}{RESET}")
        self._log(f"{DIM_COLOR}  Original dims: {self._dim_summary()}{RESET}")
        if meaning: self._log(f"{MEANING_COLOR}  Output Meaning: {meaning}{RESET}")

    def get_dimension_index(self, name):
        return self.dimension_order.index(name)

    def get_dimension(self, name):
        dimension_sizes = {
            'x': self.n_x_positions,
            'y': self.n_y_positions,
            'yaw': self.n_yaw_positions,
            'repeats': self.repeats,
            'samples': self.samples,
            'ears': self.n_ears,
            'components': self.n_components
        }
        size = dimension_sizes.get(name)
        return size

    def set_components(self, value):
        self.n_components = value
        self._log(f"[set_components] Number of components set to {value}")

    def set_dimensions(self, data_array):
        shape = data_array.shape
        if len(shape) != len(self.dimension_order):
            raise ValueError(f"Expected {len(self.dimension_order)} dimensions, got {len(shape)}")

        self.n_x_positions = shape[self.get_dimension_index('x')]
        self.n_y_positions = shape[self.get_dimension_index('y')]
        self.n_yaw_positions = shape[self.get_dimension_index('yaw')]
        self.repeats = shape[self.get_dimension_index('repeats')]
        self.samples = shape[self.get_dimension_index('samples')]
        self.n_ears = shape[self.get_dimension_index('ears')]

        self._log(f"[set_dimensions] Set from array with shape {shape}")
        self._log(f"  Dimensions: {self._dim_summary()}")

    def get_position_dimensions(self):
        return self.n_x_positions, self.n_y_positions, self.n_yaw_positions

    def get_n_positions(self):
        return int(np.prod(self.get_position_dimensions()))

    def get_within_position_dimensions(self):
        return self.repeats, self.samples, self.n_ears

    def flatten_all(self, data_array):
        """
        Flattens spatial + repeat dimensions into one, and ears into one axis.
        Output: (positions × repeats, samples × ears)
        """
        input_shape = data_array.shape
        reshaped = data_array.reshape(-1, self.samples, self.n_ears)
        flattened = np.concatenate([reshaped[..., 0], reshaped[..., 1]], axis=-1)
        output_shape = flattened.shape
        meaning = "positions × repeats, samples × ears"
        function_name = "flatten_all"
        self._log_shape_change(function_name, input_shape, output_shape, meaning)
        return flattened

    def unflatten_transformed(self, transformed, average_repeats=False):
        """
        Reconstructs array of shape (positions * repeats, components) into
        (x, y, yaw, repeats, components) or (x, y, yaw, components) if averaged.
        """
        error_message = "Number of components not set. Use set_components(n) before unflattening."
        if self.n_components is None: raise ValueError(error_message)
        n_positions = self.get_n_positions()
        expected_shape = (n_positions * self.repeats, self.n_components)
        check_shape(transformed, expected_shape)

        new_shape = self.get_position_dimensions() + (self.repeats, self.n_components)
        reshaped = np.reshape(transformed, new_shape)

        if average_repeats:
            output = np.mean(reshaped, axis=3)
            meaning = "averaged over repeats"
            function_name = "unflatten_transformed"
            self._log_shape_change(function_name, transformed.shape, output.shape, meaning)
        else:
            output = reshaped
            meaning = "x, y, yaw, repeats, components"
            function_name = "unflatten_transformed"
            self._log_shape_change(function_name, transformed.shape, output.shape, meaning)
        return output

    def unflatten_reconstructed(self, reconstructed, average_repeats=False):
        """
        Reconstructs array of shape (positions * repeats, samples * 2) into
        (x, y, yaw, repeats, samples × ears) or (x, y, yaw, samples × ears) if averaged.
        """
        n_positions = self.get_n_positions()
        expected_shape = (n_positions * self.repeats, self.samples * 2)
        check_shape(reconstructed, expected_shape)

        new_shape = self.get_position_dimensions() + (self.repeats, self.samples * 2)
        reshaped = np.reshape(reconstructed, new_shape)

        function_name = "unflatten_reconstructed"
        if average_repeats:
            output = np.mean(reshaped, axis=3)
            meaning = "averaged over repeats"
            self._log_shape_change(function_name, reconstructed.shape, output.shape, meaning)
        else:
            output = reshaped
            meaning = "x, y, yaw, repeats, samples × ears"
            self._log_shape_change(function_name, reconstructed.shape, output.shape, meaning)
        return output

    def unflatten_array(self, array):
        """
        Reshapes a flat array (n_positions,) into (x, y, yaw)
        """
        input_shape = array.shape
        output_shape = self.get_position_dimensions()
        reshaped = np.reshape(np.copy(array), output_shape)
        meaning = "x, y, yaw"
        function_name = "unflatten_array"
        self._log_shape_change(function_name, input_shape, reshaped.shape, meaning)
        return reshaped

    def flatten_position(self, data_array):
        """
        Flattens the last dimensions of the input array, depending on its structure.
        Supports both raw and transformed data, averaged or unaveraged.

        Returns:
            np.ndarray with shape (x, y, yaw, flattened_dim)
        """
        input_shape = data_array.shape
        ndim = data_array.ndim
        function_name = "flatten_position"

        # Case 1: Raw data, not averaged: (x, y, yaw, repeats, samples, ears)
        if ndim == 6 and input_shape[3] == self.repeats and input_shape[4] == self.samples and input_shape[5] == self.n_ears:
            output = data_array.reshape(self.n_x_positions,
                                        self.n_y_positions,
                                        self.n_yaw_positions,
                                        self.repeats * self.samples * self.n_ears)
            meaning = "x, y, yaw, repeats × samples × ears"
            assumption = "raw data with repeats, samples, and ears"

        # Case 2: Raw data, averaged: (x, y, yaw, samples, ears)
        elif ndim == 5 and input_shape[3] == self.samples and input_shape[4] == self.n_ears:
            output = data_array.reshape(self.n_x_positions,
                                        self.n_y_positions,
                                        self.n_yaw_positions,
                                        self.samples * self.n_ears)
            meaning = "x, y, yaw, samples × ears"
            assumption = "raw data averaged across repeats"

        # Case 3: Transformed, not averaged: (x, y, yaw, repeats, components)
        elif ndim == 5 and input_shape[3] == self.repeats and input_shape[4] == self.n_components:
            output = data_array.reshape(self.n_x_positions,
                                        self.n_y_positions,
                                        self.n_yaw_positions,
                                        self.repeats * self.n_components)
            meaning = "x, y, yaw, repeats × components"
            assumption = "transformed data with repeats"

        # Case 4: Transformed, averaged: (x, y, yaw, components)
        elif ndim == 4 and input_shape[3] == self.n_components:
            output = data_array  # Already flat
            meaning = "x, y, yaw, components"
            assumption = "transformed data averaged across repeats"

        else:
            raise ValueError(f"[flatten_position] Unrecognized input shape {input_shape} for known dimensions.")

        self._log_shape_change(function_name, input_shape, output.shape, meaning)
        self._log(f"[{function_name}] Interpreted input as: {assumption}")
        return output


# class Reshaper:
#     def __init__(self, data_array=None):
#         self.dimension_order = ['x', 'y', 'yaw', 'repeats', 'samples', 'ears']
#         self.n_x_positions = None
#         self.n_y_positions = None
#         self.n_yaw_positions = None
#         self.repeats = None
#         self.samples = None
#         self.n_ears = None
#         self.n_components = None
#         if data_array is not None: self.set_dimensions(data_array)
#
#     def get_dimension_index(self, name):
#         return self.dimension_order.index(name)
#
#     def get_dimension(self, name):
#         if name == 'x': return self.n_x_positions
#         if name == 'y': return self.n_y_positions
#         if name == 'yaw': return self.n_yaw_positions
#         if name == 'repeats': return self.repeats
#         if name == 'samples': return self.samples
#         if name == 'ears': return self.n_ears
#         if name == 'components': return self.n_components
#
#     def set_components(self, value):
#         self.n_components = value
#
#     def set_dimensions(self, data_array):
#         shape = data_array.shape
#         self.n_x_positions = shape[self.get_dimension_index('x')]
#         self.n_y_positions = shape[self.get_dimension_index('y')]
#         self.n_yaw_positions = shape[self.get_dimension_index('yaw')]
#         self.repeats = shape[self.get_dimension_index('repeats')]
#         self.samples = shape[self.get_dimension_index('samples')]
#         self.n_ears = shape[self.get_dimension_index('ears')]
#
#     def get_position_dimensions(self):
#         return self.n_x_positions, self.n_y_positions, self.n_yaw_positions
#
#     def get_n_positions(self):
#         dimensions = np.array(self.get_position_dimensions())
#         n = np.prod(dimensions)
#         return n
#
#     def get_within_position_dimensions(self):
#         return self.repeats, self.samples, self.n_ears
#
#     def flatten_data_array(self, data_array):
#         new_array = data_array.reshape(-1, *(self.samples, self.n_ears))
#         new_array = np.concatenate([new_array[..., 0], new_array[..., 1]], axis=-1)
#         return new_array
#
#     def unflatten_transformed(self, transformed, average_repeats=False):
#         n_positions = self.get_n_positions()
#         repeats = self.repeats
#         expected_shape = (n_positions * repeats, self.n_components)
#         check_shape(transformed, expected_shape)
#         new_shape = self.get_position_dimensions() + (self.repeats, self.n_components)
#         new_array = np.reshape(transformed, new_shape)
#         repeat_dimension_index = len(self.get_position_dimensions())  # Get the location of the repeat index in current result
#         if average_repeats: new_array = np.mean(new_array, axis=repeat_dimension_index)
#         return new_array
#
#     def unflatten_reconstructed(self, reconstructed, average_repeats=False):
#         n_positions = self.get_n_positions()
#         repeats = self.repeats
#         expected_shape = (n_positions * repeats, self.samples * 2)
#         check_shape(reconstructed, expected_shape)
#         new_shape = self.get_position_dimensions() + (self.repeats, self.samples * 2)
#         new_array = np.reshape(reconstructed, new_shape)
#         repeat_dimension_index = len(self.get_position_dimensions())  # Get the location of the repeat index in current result
#         if average_repeats: new_array = np.mean(new_array, axis=repeat_dimension_index)
#         return new_array
#
#     def unflatten_array(self, array):
#         array = np.copy(array)
#         shape = self.get_position_dimensions()
#         array = np.reshape(array, shape)
#         return array
