# Machine Learning Course (Andrew Ng)

My notes and practice code while working through Andrew Ng's *Machine Learning Specialization* (Coursera). I use it as the machine learning foundation for robotics research, so some of the code applies the ideas to robot dynamics and control.

> Work in progress. I update the notes and code as I go through the course.

## What's inside

| Path | Content |
|---|---|
| [notes.txt](notes.txt) | Course notes: what machine learning is, supervised vs unsupervised learning, regression vs classification, linear regression with one variable, loss and cost functions, gradient descent |
| [supervised_learning/linear_regression.py](supervised_learning/linear_regression.py) | Linear regression from scratch in plain Python: prediction, mean squared error, cost function, gradient, gradient descent, comparing learning rates |
| [supervised_learning/statistics_practice.py](supervised_learning/statistics_practice.py) | Mean, variance, standard deviation and the generalisation gap |
| [supervised_learning/robot_dynamics.py](supervised_learning/robot_dynamics.py) | Translational and rotational dynamics (force, acceleration, torque, inertia, gravity torque) and forward/inverse dynamics with NumPy |
| [supervised_learning/robot_arm.py](supervised_learning/robot_arm.py) | A one-joint robot arm in the MuJoCo simulator with PD control (experiment, in progress) |

## Run

```bash
python supervised_learning/linear_regression.py     # plain Python, no dependencies
python supervised_learning/statistics_practice.py   # plain Python
```

`robot_dynamics.py` needs `numpy`; `robot_arm.py` needs `mujoco` (`pip install numpy mujoco`).

## Related

- [robotics-research-prep](https://github.com/pakhomchik2008/robotics-research-prep): my robot learning notes and kinematics code
