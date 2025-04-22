import matplotlib
matplotlib.use('TkAgg')


from R12 import RobotBat
from matplotlib import pyplot as plt
import time

measure = True
move = True

world_x = 500
world_y = 0
world_z = 420
world_pitch = 0
world_yaw = 150

R = RobotBat.RobotBat(connect_robot=move, connect_sonar=True)
if move: R.set_position(world_x, world_y, world_z, world_yaw, world_pitch)
time.sleep(0.5)
measurement = R.measure(plot=True, db=False)

# zero = measurement[:, 0]
# one = measurement[:, 1]
# plt.figure()
# plt.plot(zero, label='zero')
# plt.plot(one, label='one')
# plt.legend()
# plt.show()



