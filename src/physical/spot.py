"""Guarded Boston Dynamics Spot command adapter. Dry-run is the default.

The adapter only issues a short body-relative SE(2) step after explicit opt-in.
A real robot, valid credentials, safe test area, operator supervision and SDK
compatibility are required. It does not claim to solve GraphNav route planning.
"""
import os


def execute_body_relative_step(x_m, y_m, yaw_rad=0.0, execute=False, hostname=None):
    goal = {'frame': 'body', 'x_m': float(x_m), 'y_m': float(y_m), 'yaw_rad': float(yaw_rad)}
    if not execute:
        return {'status': 'DRY_RUN', 'goal': goal, 'message': 'No robot command sent. Re-run with --execute-spot only after safety checks.'}
    host = hostname or os.environ.get('SPOT_HOSTNAME')
    user = os.environ.get('BOSDYN_CLIENT_USERNAME')
    password = os.environ.get('BOSDYN_CLIENT_PASSWORD')
    if not all((host, user, password)):
        raise RuntimeError('Set SPOT_HOSTNAME, BOSDYN_CLIENT_USERNAME and BOSDYN_CLIENT_PASSWORD')
    try:
        import bosdyn.client
        import bosdyn.client.util
        from bosdyn.client.robot_command import RobotCommandClient, RobotCommandBuilder
        from bosdyn.client.lease import LeaseKeepAlive
        from bosdyn.client.frame_helpers import BODY_FRAME_NAME
    except ImportError as exc:
        raise RuntimeError('Install optional dependencies: pip install -r requirements-spot.txt') from exc
    sdk = bosdyn.client.create_standard_sdk('CESIActivePerception')
    robot = sdk.create_robot(host)
    robot.authenticate(user, password)
    robot.time_sync.wait_for_sync()
    if not robot.is_powered_on():
        raise RuntimeError('Spot is not powered on. Power it on using the approved operator procedure.')
    lease_client = robot.ensure_client('lease')
    command_client = robot.ensure_client(RobotCommandClient.default_service_name)
    # Lease is held for this one supervised command only.
    with LeaseKeepAlive(lease_client, must_acquire=True):
        cmd = RobotCommandBuilder.synchro_se2_trajectory_point(
            goal['x_m'], goal['y_m'], goal['yaw_rad'], BODY_FRAME_NAME)
        command_id = command_client.robot_command(cmd)
        return {'status': 'COMMAND_SENT', 'goal': goal, 'command_id': command_id,
                'message': 'Command submitted; operator must monitor robot and use emergency stop if needed.'}
