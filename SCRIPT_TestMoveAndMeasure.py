#import matplotlib
#matplotlib.use('TkAgg')


from R12 import RobotBat
from matplotlib import pyplot as plt
import time
import numpy as np

measure = True
move = True

world_x = 1000
world_y = 0
world_z = 460
world_pitch = 0
world_yaw = 270 - 30
repeats = 10


R = RobotBat.RobotBat(connect_robot=move, connect_sonar=measure)
if move: R.set_position(world_x, world_y, world_z, world_yaw, world_pitch)
time.sleep(0.5)
if measure:
    measurements = []
    for i in range(repeats):
        measurement = R.measure(plot=False, db=False)
        measurements.append(measurement)
        time.sleep(0.1)
    measurements = np.array(measurements)
    mean = np.mean(measurements, axis=0)
    plt.figure()
    plt.plot(mean)
    plt.show()



# zero = measurement[:, 0]
# one = measurement[:, 1]
# plt.figure()
# plt.plot(zero, label='zero')
# plt.plot(one, label='one')
# plt.legend()
# plt.show()



