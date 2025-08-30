# import matplotlib
# matplotlib.use('TkAgg')

from R12 import RobotBat
from R12 import PushOver as Message
from library import Utils
from os import path
import numpy as np
import pickle
import time
import sys
import inspect
import easygui
import random

############## SET POSITION PARAMETERS HERE
run = True
pitch = 0
repeats = 10
x_positions = np.linspace(-1000, 200, 41)
y_positions = np.asarray([0])  # np.asarray([-150, -100, -50, 0]) #np.linspace(-100, 100, 17)
z_position = 460
yaw_positions = np.linspace(240, 300, 11)
# pole = 'B'
# side = '1'
# replication = 2
ping_interval = 50
robot_verbose = False
wait_time = 30
description = 'Set_FlatRep1'
file_name = 'Set_FlatRep1'
###########################################
#file_name = f'P{pole}S{side}R{replication}'

script_text = inspect.getsource(sys.modules[__name__])

# This indicates the Z values to be used for the corresponding Y values
# This compensates for the reduced reach of the robot at higher Y values
# Only used if z_position is not set or equal to 0
y_extents = [0, 100, 200, 300]
z_extents = [500, 400, 300, 300]

full_file_name = path.join('data', file_name + '.pck')

combinations = Utils.generate_combinations(x_positions, y_positions, yaw_positions)
Utils.summarize_combinations(combinations)

R = RobotBat.RobotBat(connect_robot=True, connect_sonar=True)
if not robot_verbose: R.logger.console_log = []

test_data = R.measure(plot=True)
test_data_shape = test_data.shape
nr_x_positions = len(x_positions)
nr_y_positions = len(y_positions)
nr_yaw_positions = len(yaw_positions)

data_array = np.zeros((nr_x_positions, nr_y_positions, nr_yaw_positions, repeats, test_data_shape[0], test_data_shape[1]))
success_array = np.zeros((nr_x_positions, nr_y_positions, nr_yaw_positions))

# Check whether an existing file matches the settings
last_index = 0
parameters = [combinations, pitch, y_extents, z_extents]
existing_matches, existing_data = Utils.check_existing_matches(full_file_name, parameters)

if not run: sys.exit()

if existing_matches:
    action = Utils.ask_action()
    if action == 'Stop script':
        print('Stopped by user')
        sys.exit()
    if action == 'Continue existing data':
        data_array = existing_data['data_array']
        success_array = existing_data['success_array']
        last_index = existing_data['last_index']

# Ask whether to start...
#
R.set_position(-300, 0, z_position, 0, 0)
easygui.msgbox(msg='Start')
time.sleep(wait_time)
done = False
try:
    for index, combination in enumerate(combinations):
        if index == 0 and ping_interval: Message.send('Started ' + file_name)
        iteration_message = 'Position ' + str(index + 1) + ' of ' + str(len(combinations))
        if ping_interval and index > 0 and index % ping_interval == 0: Message.send(iteration_message)
        if index < last_index: continue
        print('#' * 25)
        print('>>>>' + iteration_message)
        print('#' * 25)

        # Get location parameters
        position = combination[0]
        current_x = position[0]
        current_y = position[1]
        current_yaw = position[2]
        # Get indices
        indices = combination[1]
        x_index = indices[0]
        y_index = indices[1]
        yaw_index = indices[2]

        if not z_position: z_position = np.interp(current_y, y_extents, z_extents)
        move_result = R.set_position(current_x, current_y, z_position, current_yaw, pitch)
        success_array[x_index, y_index, yaw_index] = move_result

        # Now do the actual measurements
        time.sleep(1)
        for i in range(repeats):
            print('Measurement ' + str(i + 1) + ' of ' + str(repeats))
            delay = random.uniform(0.1, 0.25)
            time.sleep(delay)
            plot = False
            if i == repeats - 1 and index % 50 == 0: plot = True
            data = R.measure(plot=plot, title=str(position))
            data_array[x_index, y_index, yaw_index, i, :, :] = data

        data_to_save = {
            'data_array': data_array,
            'success_array': success_array,
            'combinations': combinations,
            'x_positions': x_positions,
            'y_positions': y_positions,
            'y_extents': y_extents,
            'z_extents': z_extents,
            'yaw_positions': yaw_positions,
            'pitch': pitch,
            'repeats': repeats,
            'description': description,
            'script_text': script_text,
            'last_index': index,
            'time': time.asctime()
        }

        # We save the data after each iteration
        file = open(full_file_name, 'wb')
        pickle.dump(data_to_save, file)
        file.close()
    done = True
    if ping_interval:
        Message.send('Done: ' + file_name)
        # return the robot to the start position
        world_x = -900
        world_y = 0
        world_z = 460
        world_pitch = 0
        world_yaw = 0
        R.set_position(world_x, world_y, world_z, world_yaw, world_pitch)

finally:
    if not done and ping_interval: Message.send('Error occurred')
    print(done)

