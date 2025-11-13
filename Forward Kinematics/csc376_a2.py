from os import error
import roboticstoolbox as rtb
from spatialmath import SE3, SO3, Twist3
from math import pi
import numpy as np
import pandas as pd

# Panda parameters from https://frankaemika.github.io/docs/control_parameters.html#denavithartenberg-parameters
def forwardKinematicsPoESpace(q):
    M = robot.fkine(robot.qz) # home pose matrix M

    # Spatial Twists (S1 to S7)
    # Si = ([wi], [vi])
    S1 = Twist3([0, 0, 1], [0, 0, 0])
    S2 = Twist3([0, -1, 0], [-0.333, 0, 0])
    S3 = Twist3([0, 0, 1], [0, 0, 0]) 
    S4 = Twist3([0, 1, 0], [0.649, 0, -0.0825])
    S5 = Twist3([0, 0, 1], [0, 0, 0]) 
    S6 = Twist3([0, -1, 0], [-0.758, 0, 0])
    S7 = Twist3([0, 0, 1], [0, 0, 0])
    TWISTS = [S1, S2, S3, S4, S5, S6, S7]

    T = M.copy()
    for i in range(7): # Panda Robot has 7 joints
        SiTheta = TWISTS[i].exp(q[i])
        T = SiTheta*T
        
    return T

def forwardKinematicsPoEBody(q):
    M = robot.fkine(robot.qz) # home pose matrix M

    # Spatial Twists (S1 to S7)
    # Si = ([wi], [vi])
    S1 = Twist3([0, 0, 1], [0, 0, 0])
    S2 = Twist3([0, -1, 0], [-0.333, 0, 0])
    S3 = Twist3([0, 0, 1], [0, 0, 0]) 
    S4 = Twist3([0, 1, 0], [0.649, 0, -0.0825])
    S5 = Twist3([0, 0, 1], [0, 0, 0]) 
    S6 = Twist3([0, -1, 0], [-0.758, 0, 0])
    S7 = Twist3([0, 0, 1], [0, 0, 0])
    S_TWISTS = [S1, S2, S3, S4, S5, S6, S7]

    # Converting the Spatial Twists (S_TWISTS) to Body Twists (TWISTS)
    MInv = M.inv() # M^-1, inverse of home pose matrix
    AdjointMInv = MInv.Ad() # Adjoint M^-1
    TWISTS = []

    # Using spatial twist at i to calculate body twist at i
    for x in S_TWISTS:
        Bi = Twist3(AdjointMInv @ x.A)
        TWISTS.append(Bi)

    # For later calculations, we need to iterate backwards through the joints.
    # For simplicity, rather than modifying the iteration style, we'll reverse the list of body twists.
    TWISTS.reverse()

    T = M.copy()
    for i in range(7): # Panda Robot has 7 joints
        BiTheta = TWISTS[i].exp(q[6 - i])
        # Using q[6-i] because q must also be iterated through backwards
        T = T*BiTheta
        
    return T

def evalManufacturingTolerances():
    # Define flawed robot
    FlawedRobo = robot.links.copy()
    FlawedRobo[0].d = 0.383
    FlawedRobo[2].alpha = 1.5807
    FlawedRobo = rtb.DHRobot(FlawedRobo)
    FlawedRobo.tool = SE3()

    # GENERATE SAMPLES
    Errors = [] # Errors in pose
    for i in range(1000):
        # Generate random config
        RandConfig = robot.random_q()
        #calc forward kinematics for both robos
        T_ideal = robot.fkine(RandConfig)
        T_flawed = FlawedRobo.fkine(RandConfig)
        
        #Calculate and store error
        T_error = T_flawed @ T_ideal.inv()
        error_twist = T_error.twist()
        Errors.append(error_twist)


    # Calculate mean, standard dev and max for list:
    Errors = np.array(Errors)
    Mean = np.mean(Errors, axis=0)
    StandardDev = np.std(Errors, axis=0)
    AbsMax = np.max(np.abs(Errors), axis=0)

    results = pd.DataFrame({
        'Mean Error': Mean,
        'Std Dev Error': StandardDev,
        'Max Abs Error': AbsMax
    }, index=['Position X (m)', 'Position Y (m)', 'Position Z (m)', 
              'Orientation X (rad)', 'Orientation Y (rad)', 'Orientation Z (rad)'])


    # Print Error Report:
    print("\n-------------- Q1.3: Error Analysis Report --------------")
    print(results.to_string())

    return 0     



# Load the robot model
robot = rtb.models.DH.Panda() # Ideal Robot (Q1.3)
robot.tool = SE3() # we remove the tool offset as we are only interesed in the FK to the end-effector

# Q1.1 - DONE!
poe = forwardKinematicsPoESpace(robot.qz)
print("\n FK POE space", poe)

# Q1.2 - DONE!
poe_b = forwardKinematicsPoEBody(robot.qz)
print("\n FK POE body", poe_b)

# You can compare your implementation of the forward kinematics with the one from prtb
# test with multiple valid robot configurations
dhres = robot.fkine(robot.qz)
print("\n FK DH",dhres)

# Q1.3
evalManufacturingTolerances()