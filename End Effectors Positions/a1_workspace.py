import numpy as np
import matplotlib.pyplot as plt
from roboticstoolbox import DHRobot, RevoluteMDH, PrismaticMDH


joint1 = PrismaticMDH(a=0, alpha=0, theta=0, offset=2.0, qlim=[0, 0.5])
joint2 = RevoluteMDH(a=0, alpha=np.pi/2, d=0.0, offset=0.0, qlim=[-np.pi/2, np.pi/2])
joint3 = PrismaticMDH(a=0, alpha=-np.pi/2, theta=0, offset=1.0, qlim=[0, 0.5])

robot_model = DHRobot([joint1, joint2, joint3], name="Robot")

q_init = [0, 0, 0]


T1 = robot_model.links[0].A(q_init[0])
T2 = T1 @ robot_model.links[1].A(q_init[1])
T3 = T2 @ robot_model.links[2].A(q_init[2])


joints_xyz = np.array([[0, 0, 0],T1.t,T2.t,T3.t])


num_points = 10
d1_vals = np.linspace(0, 0.5, num_points)
theta2_vals = np.linspace(-np.pi/2, np.pi/2, num_points)
d3_vals = np.linspace(0, 0.5, num_points)

workspace_points = []

for d1 in d1_vals:
    for theta2 in theta2_vals:
        for d3 in d3_vals:
            q_sample = [d1, theta2, d3]
            T = robot_model.fkine(q_sample)
            workspace_points.append(T.t)

workspace_points = np.array(workspace_points)

x_lo, y_lo, z_lo = np.min(workspace_points, axis=0)
x_hi, y_hi, z_hi = np.max(workspace_points, axis=0)

box_vertices = np.array([
    [x_lo, y_lo, z_lo], [x_hi, y_lo, z_lo], [x_hi, y_hi, z_lo], [x_lo, y_hi, z_lo],
    [x_lo, y_lo, z_hi], [x_hi, y_lo, z_hi], [x_hi, y_hi, z_hi], [x_lo, y_hi, z_hi]
])

box_edges = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7)
]



fig = plt.figure(figsize=(10, 8))
axis = fig.add_subplot(111, projection='3d')
# Plot robot links using joint positions'


for edge in box_edges:
    p1, p2 = box_vertices[edge[0]], box_vertices[edge[1]]
    axis.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 'k--', linewidth=1)

axis.plot(joints_xyz[:, 0], joints_xyz[:, 1], joints_xyz[:, 2],
          marker='o', linestyle='-', color='forestgreen', label='Robot Configuration')


axis.scatter(workspace_points[:, 0], workspace_points[:, 1], workspace_points[:, 2],
             c='deepskyblue', s=8, alpha=0.5, label='End-Effector Reach')


axis.set_xlabel('X (m)', labelpad=10)
axis.set_ylabel('Y (m)', labelpad=10)
axis.set_zlabel('Z (m)', labelpad=10)
axis.set_title('Workspace Visualization of DHR Robot', pad=15)
axis.legend()


pad = 0.5
axis.set_xlim([x_lo - pad, x_hi + pad])
axis.set_ylim([y_lo - pad, y_hi + pad])
axis.set_zlim([z_lo - pad, z_hi + pad])

plt.tight_layout()
plt.savefig("workspace_plot.png", dpi=300)
plt.show()


# separate robot visualization (zero config)
robot_model.plot(q_init, backend='pyplot', block=True)
plt.pause(0.001) 
fig_new = plt.gcf()  
fig_new.suptitle("Robot in Zero Configuration (robot.plot)")
fig_new.savefig('robot_zero_config.png', dpi=300)
plt.show()
