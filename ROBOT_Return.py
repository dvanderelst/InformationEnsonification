#import matplotlib

from R12 import RobotBat

world_x = -900
world_y = 0
world_z = 460
world_pitch = 0
world_yaw = 0



R = RobotBat.RobotBat(connect_robot=True, connect_sonar=False)
R.set_position(world_x, world_y, world_z, world_yaw, world_pitch)