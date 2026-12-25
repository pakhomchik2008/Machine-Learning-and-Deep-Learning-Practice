import mujoco
import mujoco.viewer
import time

from supervised_learning.robot_dynamics import torque

xml = """
<mujoco model="robot_arm">
    <worldbody>
        <geom type="plane" size="3 3 0.1"/>

        <body name="arm" pos="0 0 1.5">

            <joint name="shoulder"
                   type="hinge"
                   axis="0 1 0"
                   damping="0.5"/>

            <geom type="capsule"
                  fromto="0 0 0 1 0 0"
                  size="0.05"
                  mass="1"
                  rgba="0 0.5 1 1"/>
                  
            <>

        </body>
    </worldbody>

    <actuator>
        <motor name="shoulder_motor"
               joint="shoulder"
               gear="1"/>
    </actuator>
</mujoco>
"""
import math
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)


target = math.radians(45)
kp = 10
kd = 5

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        position = data.qpos[0]
        velocity = data.qvel[0]
        error = target - position
        P = kp * error
        D = -kd * velocity
        torque = P + D
        data.ctrl[0] = torque
        new_data = data.qfrc_bias[0]
        torque = kp * error - kd * velocity + new_data


        mujoco.mj_step(model, data)     # calculate robot dynamics
        viewer.sync()       #display new robot position
        print(
            round(data.qpos[0], 3),
            round(data.qvel[0], 3),
            round(data.qacc[0], 3)
        )
        time.sleep(model.opt.timestep)

