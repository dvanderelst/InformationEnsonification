from itertools import product
from os import path
import pickle
import easygui

def check_existing_matches(full_file_name, current_parameters):
    # Unpack the current parameters
    combinations = current_parameters[0]
    pitch = current_parameters[1]
    y_extents = current_parameters[2]
    z_extents = current_parameters[3]

    existing_matches = False
    existing_data = None
    if path.exists(full_file_name):
        file = open(full_file_name, 'rb')
        existing_data = pickle.load(file)
        file.close()
        # Get the parameters from the existing data
        existing_combinations = existing_data['combinations']
        existing_pitch = existing_data['pitch']
        existing_y_extents = existing_data['y_extents']
        existing_z_extents = existing_data['z_extents']
        # Check if the parameters match the current parameters
        existing_matches = True
        if not combinations == existing_combinations: existing_matches = False
        if not pitch == existing_pitch: existing_matches = False
        if not y_extents == existing_y_extents: existing_matches = False
        if not z_extents == existing_z_extents: existing_matches = False
    return existing_matches, existing_data

def ask_action():
    prompt = "Matching Data file already exists. What do you want to do?"
    choices = ["Continue existing data", "Start from scratch", "Stop script"]
    choice = easygui.buttonbox(prompt, choices=choices)
    return choice


def generate_combinations(x_vals, y_vals, yaw_vals):
    combinations = []
    for (i, x), (j, y), (k, yaw) in product(enumerate(x_vals), enumerate(y_vals), enumerate(yaw_vals)):
        combinations.append(((x, y, yaw), (i, j, k)))
    return combinations


def summarize_combinations(combinations):
    x_vals = sorted(set(x for (x, _, _), _ in combinations))
    y_vals = sorted(set(y for (_, y, _), _ in combinations))
    yaw_vals = sorted(set(yaw for (_, _, yaw), _ in combinations))

    x_step_size = 'None'
    y_step_size = 'None'
    yaw_step_size = 'None'
    if len(x_vals)>1: x_step_size = x_vals[1] - x_vals[0]
    if len(y_vals)>1: y_step_size = y_vals[1] - y_vals[0]
    if len(yaw_vals)>1: yaw_step_size = yaw_vals[1] - yaw_vals[0]

    print("Summary of Generated Combinations:")
    print(f" - X values: {x_vals[0]} to {x_vals[-1]} ({len(x_vals)} unique), step size {x_step_size}")
    print(f" - Y values: {y_vals[0]} to {y_vals[-1]} ({len(y_vals)} unique), step size {y_step_size}")
    print(f" - Yaw values: {yaw_vals[0]} to {yaw_vals[-1]} ({len(yaw_vals)} unique), step size {yaw_step_size}")
    print(f" - Total combinations: {len(combinations)}")