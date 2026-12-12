import re
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String
from std_srvs.srv import Trigger
import serial

from drill_arm_interfaces.action import Home, MoveY, DrillToDepth

# ── Safety / timing constants ────────────────────────────────────────────────
STATUS_TIMEOUT_S = 1.0       # how long to wait for a fresh STATUS line
ACK_TIMEOUT_S = 1.0          # how long to wait for ACK/ERR after a command
MAX_MISSED_STATUS = 3        # consecutive missed STATUS replies before giving up
RECONNECT_PERIOD_S = 1.0     # delay between serial re-open attempts
POSITION_TOLERANCE_MM = 0.5  # how close to the target counts as "arrived"
LOOP_PERIOD_S = 0.05         # pause between polls inside an action
Y_MIN_MM, Y_MAX_MM = 0.0, 480.0   # same limits as the firmware

# A STATUS line is trusted only if it contains all of these (CALIBRATING is the
# last field, so a truncated line will be missing it).
REQUIRED_STATUS_KEYS = ('Y', 'MOVING', 'HOMING', 'FAULT_ACTIVE', 'CALIBRATING')


class DrillArmBridge(Node):

    def __init__(self):
        super().__init__('drill_arm_bridge')

        # ── Serial port ──────────────────────────────────────────────────────
        self.declare_parameter('port', '/dev/ttyACM0')
        self.declare_parameter('baud', 115200)
        self._port = self.get_parameter('port').value
        self._baud = self.get_parameter('baud').value

        self.ser = None
        self.connected = False
        self.serial_lock = threading.Lock()

        # Shared state, protected by self._cond (the reader thread writes it)
        self._cond = threading.Condition()
        self.status = {}
        self._status_seq = 0          # grows with every complete STATUS line
        self._reply_seq = 0           # grows with every ACK / ERR line
        self._last_reply = ''
        self._epoch = 0               # changes on disconnect or Teensy reset (READY)

        # Set by stop/estop so that a running action ends immediately
        self._abort = threading.Event()
        # Only one action at a time
        self._busy = False
        self._busy_lock = threading.Lock()

        self._open_serial()

        # ── Topics ───────────────────────────────────────────────────────────
        # Publishes the raw STATUS line so the CLI and any other node can read it
        self.status_pub = self.create_publisher(String, '/drill_arm/status', 10)

        # Services, topics and the timer share one group, actions another, and
        # both are reentrant, so STOP is handled while an action is running
        # (requires a MultiThreadedExecutor, see main()).
        self._svc_group = ReentrantCallbackGroup()
        self._act_group = ReentrantCallbackGroup()

        # Raw command topic — anything published here is sent straight to Teensy
        self.create_subscription(String, '/drill_arm/command', self._cmd_cb, 10,
                                 callback_group=self._svc_group)

        # ── Services ─────────────────────────────────────────────────────────
        g = self._svc_group
        self.create_service(Trigger, '/drill_arm/stop',        self._stop_cb,        callback_group=g)
        self.create_service(Trigger, '/drill_arm/estop',       self._estop_cb,       callback_group=g)
        self.create_service(Trigger, '/drill_arm/clear_fault', self._clear_fault_cb, callback_group=g)
        self.create_service(Trigger, '/drill_arm/tare',        self._tare_cb,        callback_group=g)
        # BOOT = home -> tare -> baseline calibration, all sequenced on the Teensy.
        # Fire-and-forget: watch HOMING= / CALIBRATING= on /drill_arm/status for progress.
        self.create_service(Trigger, '/drill_arm/boot',        self._boot_cb,        callback_group=g)
        # SET_HOME forces the current position to be Y=0 without moving.
        self.create_service(Trigger, '/drill_arm/set_home',    self._set_home_cb,    callback_group=g)

        # ── Action servers ───────────────────────────────────────────────────
        def make_server(action_type, name, execute):
            return ActionServer(self, action_type, name, execute,
                                goal_callback=self._goal_cb,
                                cancel_callback=self._cancel_cb,
                                callback_group=self._act_group)

        self._home_as  = make_server(Home,         '/drill_arm/home',           self._home_execute)
        self._move_as  = make_server(MoveY,        '/drill_arm/move_y',         self._move_execute)
        self._drill_as = make_server(DrillToDepth, '/drill_arm/drill_to_depth', self._drill_execute)

        # ── Background serial reader thread ───────────────────────────────────
        self._running = True
        threading.Thread(target=self._serial_reader, daemon=True).start()

        # Poll STATUS every second so the topic stays live
        self.create_timer(1.0, self._poll_timer_cb, callback_group=self._svc_group)

        self.get_logger().info(f'Drill arm bridge started on {self._port}')

    # ── Serial connection ────────────────────────────────────────────────────

    def _open_serial(self) -> bool:
        try:
            ser = serial.Serial(self._port, self._baud, timeout=1.0)
        except (serial.SerialException, OSError) as e:
            self.get_logger().warn(f'Cannot open {self._port}: {e}')
            return False
        with self.serial_lock:
            self.ser = ser
        with self._cond:
            self.connected = True
            self._cond.notify_all()
        self.get_logger().info(f'Serial connected on {self._port}')
        return True

    def _mark_disconnected(self, why):
        with self.serial_lock:
            ser, self.ser = self.ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        with self._cond:
            was_connected = self.connected
            self.connected = False
            self._epoch += 1          # running actions must notice and abort
            self._cond.notify_all()
        if was_connected:
            self.get_logger().error(f'Serial disconnected: {why}')

    def _send(self, cmd: str) -> bool:
        """Send one command line. Returns False when the serial port is not usable."""
        with self.serial_lock:
            ser = self.ser
            if ser is None:
                return False
            try:
                ser.write((cmd + '\n').encode())
                return True
            except (serial.SerialException, OSError) as e:
                err = e
        self._mark_disconnected(err)
        return False

    def _serial_reader(self):
        while self._running:
            ser = self.ser
            if ser is None:
                if not self._open_serial():
                    time.sleep(RECONNECT_PERIOD_S)
                continue
            try:
                raw = ser.readline().decode('utf-8', errors='ignore').strip()
            except (serial.SerialException, OSError) as e:
                self._mark_disconnected(e)
                continue
            except Exception as e:
                self.get_logger().error(f'Serial read error: {e}')
                continue
            if raw:
                self._handle_line(raw)

    def _handle_line(self, raw: str):
        if raw.startswith('STATUS'):
            parsed = self._parse_status(raw)
            msg = String()
            msg.data = raw
            self.status_pub.publish(msg)
            if all(k in parsed for k in REQUIRED_STATUS_KEYS):
                with self._cond:
                    self.status = parsed
                    self._status_seq += 1
                    self._cond.notify_all()
            else:
                self.get_logger().warn(f'Incomplete STATUS line ignored: {raw}')
        elif raw.startswith('ACK') or raw.startswith('ERR'):
            if raw.startswith('ERR'):
                self.get_logger().warn(f'Teensy: {raw}')
            with self._cond:
                self._reply_seq += 1
                self._last_reply = raw
                self._cond.notify_all()
        elif raw.startswith('READY') or raw.startswith('INFO'):
            # INFO lines: AUTO_TARE_AFTER_HOME, BOOT_TARE_DONE, BASELINE_CAL_* progress
            self.get_logger().info(f'Teensy: {raw}')
            if raw.startswith('READY'):
                # The Teensy rebooted: whatever was running is gone.
                with self._cond:
                    self._epoch += 1
                    self._cond.notify_all()

    @staticmethod
    def _parse_status(line: str) -> dict:
        result = {}
        for m in re.finditer(r'(\w+)=([\-\d.]+)', line):
            try:
                result[m.group(1)] = float(m.group(2))
            except ValueError:
                result[m.group(1)] = m.group(2)
        return result

    # ── Request helpers ──────────────────────────────────────────────────────

    def _wait_for_fresh_status(self, timeout=None):
        """Ask for STATUS and return a NEW, complete status dict, or None on timeout."""
        timeout = STATUS_TIMEOUT_S if timeout is None else timeout
        with self._cond:
            start = self._status_seq
        if not self._send('STATUS'):
            return None
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._status_seq == start:
                left = deadline - time.monotonic()
                if left <= 0 or not self._cond.wait(left):
                    if self._status_seq == start:
                        return None
            return dict(self.status)

    def _request(self, cmd: str, ack: str):
        """Send cmd and wait for its reply. Returns (ok, reply_text)."""
        with self._cond:
            start = self._reply_seq
        if not self._send(cmd):
            return False, 'serial not connected'
        deadline = time.monotonic() + ACK_TIMEOUT_S
        with self._cond:
            while self._reply_seq == start:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False, f'no reply from Teensy to {cmd.split()[0]}'
                self._cond.wait(left)
            reply = self._last_reply
        if reply.startswith('ACK') and ack in reply:
            return True, reply
        return False, reply

    def _poll_timer_cb(self):
        self._send('STATUS')

    # ── Topic callback ───────────────────────────────────────────────────────

    def _cmd_cb(self, msg: String):
        self._send(msg.data)

    # ── Service callbacks ────────────────────────────────────────────────────

    def _service(self, response, cmd, ack, ok_msg):
        ok, reply = self._request(cmd, ack)
        response.success = ok
        response.message = ok_msg if ok else f'{cmd} failed: {reply}'
        return response

    def _stop_cb(self, _, response):
        self._abort.set()               # end any running action right away
        return self._service(response, 'STOP', 'STOP', 'STOP acknowledged')

    def _estop_cb(self, _, response):
        self._abort.set()
        return self._service(response, 'ESTOP', 'ESTOP', 'ESTOP acknowledged')

    def _clear_fault_cb(self, _, response):
        return self._service(response, 'CLEAR_FAULT', 'CLEAR_FAULT', 'Fault cleared')

    def _tare_cb(self, _, response):
        return self._service(response, 'TARE', 'TARE', 'TARE done')

    def _boot_cb(self, _, response):
        return self._service(response, 'BOOT', 'BOOT',
                             'BOOT sequence started (home -> tare -> baseline calibration)')

    def _set_home_cb(self, _, response):
        return self._service(response, 'SET_HOME', 'SET_HOME',
                             'SET_HOME done — current position is now Y=0')

    # ── Action server callbacks ──────────────────────────────────────────────

    def _goal_cb(self, _goal_request):
        with self._busy_lock:
            if self._busy:
                self.get_logger().warn('Goal rejected: another action is running')
                return GoalResponse.REJECT
            self._busy = True
        return GoalResponse.ACCEPT

    def _cancel_cb(self, _goal_handle):
        return CancelResponse.ACCEPT

    def _begin_action(self):
        """Common start of every action. Returns the epoch to watch."""
        self._abort.clear()
        with self._cond:
            return self._epoch

    def _end_action(self):
        with self._busy_lock:
            self._busy = False

    def _interrupted(self, goal_handle, epoch):
        """Reason the action must end now, or None."""
        if self._abort.is_set():
            return 'Stopped by STOP/ESTOP'
        with self._cond:
            if not self.connected:
                return 'Serial disconnected'
            if self._epoch != epoch:
                return 'Teensy reset or connection lost'
        return None

    def _poll(self, missed):
        """One status poll. Returns (status or None, new missed count)."""
        s = self._wait_for_fresh_status()
        return s, (0 if s is not None else missed + 1)

    # ── Action: HOME ─────────────────────────────────────────────────────────

    def _home_result(self, ok, msg):
        result = Home.Result()
        result.success = ok
        result.message = msg
        return result

    def _home_execute(self, goal_handle):
        try:
            return self._home_run(goal_handle)
        finally:
            self._end_action()

    def _home_run(self, goal_handle):
        epoch = self._begin_action()
        ok, reply = self._request('HOME', 'HOME')
        if not ok:
            self._send('STOP')
            goal_handle.abort()
            return self._home_result(False, f'HOME not accepted: {reply}')

        feedback = Home.Feedback()
        missed = 0
        done_polls = 0

        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                self._send('STOP')
                goal_handle.canceled()
                return self._home_result(False, 'Cancelled')

            why = self._interrupted(goal_handle, epoch)
            if why:
                self._send('STOP')
                goal_handle.abort()
                return self._home_result(False, why)

            s, missed = self._poll(missed)
            if s is None:
                if missed >= MAX_MISSED_STATUS:
                    self._send('STOP')
                    goal_handle.abort()
                    return self._home_result(False, 'Teensy not responding')
                continue

            feedback.current_mm = float(s.get('Y', 0))
            if s.get('CALIBRATING', 0):
                feedback.phase = 'calibrating_baseline'
            elif s.get('HOMING', 0):
                feedback.phase = 'homing'
            else:
                feedback.phase = 'approach'
            goal_handle.publish_feedback(feedback)

            if s.get('FAULT_ACTIVE', 0) == 1:
                goal_handle.abort()
                return self._home_result(False, f"Fault {int(s.get('FAULT', 0))}")

            finished = (s.get('HOMED', 0) == 1 and s.get('HOMING', 0) == 0
                        and s.get('CALIBRATING', 0) == 0 and s.get('MOVING', 0) == 0)
            done_polls = done_polls + 1 if finished else 0
            if done_polls >= 2:        # two clean readings in a row
                break
            time.sleep(LOOP_PERIOD_S)
        else:
            self._send('STOP')
            goal_handle.abort()
            return self._home_result(False, 'ROS shutting down')

        goal_handle.succeed()
        return self._home_result(True, 'Homed — Y=0')

    # ── Action: MOVE Y ───────────────────────────────────────────────────────

    def _move_result(self, ok, msg, final_mm):
        result = MoveY.Result()
        result.success = ok
        result.message = msg
        result.final_mm = float(final_mm)
        return result

    def _move_execute(self, goal_handle):
        try:
            return self._move_run(goal_handle)
        finally:
            self._end_action()

    def _move_run(self, goal_handle):
        epoch = self._begin_action()
        target = min(max(float(goal_handle.request.target_mm), Y_MIN_MM), Y_MAX_MM)
        speed = goal_handle.request.speed_mm_s
        last_y = 0.0

        ok, reply = self._request(f'MOVE Y={target:.1f} SPEED={speed:.1f}', 'MOVE')
        if not ok:
            self._send('STOP')
            goal_handle.abort()
            return self._move_result(False, f'MOVE not accepted: {reply}', last_y)

        feedback = MoveY.Feedback()
        missed = 0

        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                self._send('STOP')
                goal_handle.canceled()
                return self._move_result(False, 'Cancelled', last_y)

            why = self._interrupted(goal_handle, epoch)
            if why:
                self._send('STOP')
                goal_handle.abort()
                return self._move_result(False, why, last_y)

            s, missed = self._poll(missed)
            if s is None:
                if missed >= MAX_MISSED_STATUS:
                    self._send('STOP')
                    goal_handle.abort()
                    return self._move_result(False, 'Teensy not responding', last_y)
                continue

            last_y = float(s.get('Y', 0))
            feedback.current_mm = last_y
            feedback.moving = bool(s.get('MOVING', 0))
            goal_handle.publish_feedback(feedback)

            if s.get('FAULT_ACTIVE', 0) == 1:
                goal_handle.abort()
                return self._move_result(False, f"Fault {int(s.get('FAULT', 0))}", last_y)

            if s.get('MOVING', 0) == 0 and s.get('HOMING', 0) == 0:
                break
            time.sleep(LOOP_PERIOD_S)
        else:
            self._send('STOP')
            goal_handle.abort()
            return self._move_result(False, 'ROS shutting down', last_y)

        # Stopped moving: did we actually get there?
        if abs(last_y - target) > POSITION_TOLERANCE_MM:
            goal_handle.abort()
            return self._move_result(False, f'Stopped at Y={last_y:.1f}, target was {target:.1f}', last_y)

        goal_handle.succeed()
        return self._move_result(True, 'Move complete', last_y)

    # ── Action: DRILL TO DEPTH ───────────────────────────────────────────────

    def _drill_result(self, ok, msg, final_mm, force_g):
        result = DrillToDepth.Result()
        result.success = ok
        result.message = msg
        result.final_mm = float(final_mm)
        result.final_force_g = float(force_g)
        return result

    def _drill_execute(self, goal_handle):
        try:
            return self._drill_run(goal_handle)
        finally:
            self._end_action()

    def _drill_run(self, goal_handle):
        epoch = self._begin_action()
        depth = min(max(float(goal_handle.request.depth_mm), Y_MIN_MM), Y_MAX_MM)
        speed = goal_handle.request.speed_mm_s
        pct = goal_handle.request.drill_percent
        last_y, last_force = 0.0, 0.0

        def stop_all():
            self._send('STOP')
            self._send('DRILL PERCENT=0')

        ok, reply = self._request(f'DRILL PERCENT={pct}', 'DRILL')
        if not ok:
            stop_all()
            goal_handle.abort()
            return self._drill_result(False, f'DRILL not accepted: {reply}', last_y, last_force)
        time.sleep(0.5)
        ok, reply = self._request(f'MOVE Y={depth:.1f} SPEED={speed:.1f}', 'MOVE')
        if not ok:
            stop_all()
            goal_handle.abort()
            return self._drill_result(False, f'MOVE not accepted: {reply}', last_y, last_force)

        feedback = DrillToDepth.Feedback()
        feedback.drill_percent = pct
        missed = 0

        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                stop_all()
                goal_handle.canceled()
                return self._drill_result(False, 'Cancelled', last_y, last_force)

            why = self._interrupted(goal_handle, epoch)
            if why:
                stop_all()
                goal_handle.abort()
                return self._drill_result(False, why, last_y, last_force)

            s, missed = self._poll(missed)
            if s is None:
                if missed >= MAX_MISSED_STATUS:
                    stop_all()
                    goal_handle.abort()
                    return self._drill_result(False, 'Teensy not responding', last_y, last_force)
                continue

            last_y = float(s.get('Y', 0))
            last_force = float(s.get('FORCE_G', 0))
            feedback.current_mm = last_y
            feedback.force_g = last_force
            feedback.moving = bool(s.get('MOVING', 0))
            goal_handle.publish_feedback(feedback)

            fault = int(s.get('FAULT', 0))

            # Ground contact = success
            if fault == 9:
                self._send('DRILL PERCENT=0')
                goal_handle.succeed()
                return self._drill_result(True, 'Ground contact reached', last_y, last_force)

            if s.get('FAULT_ACTIVE', 0) == 1:
                self._send('DRILL PERCENT=0')
                goal_handle.abort()
                return self._drill_result(False, f'Fault {fault}', last_y, last_force)

            if s.get('MOVING', 0) == 0:
                break
            time.sleep(LOOP_PERIOD_S)
        else:
            stop_all()
            goal_handle.abort()
            return self._drill_result(False, 'ROS shutting down', last_y, last_force)

        self._send('DRILL PERCENT=0')

        # Stopped moving: did we actually reach the requested depth?
        if abs(last_y - depth) > POSITION_TOLERANCE_MM:
            goal_handle.abort()
            return self._drill_result(False, f'Stopped at Y={last_y:.1f}, depth was {depth:.1f}',
                                      last_y, last_force)

        goal_handle.succeed()
        return self._drill_result(True, 'Drill complete', last_y, last_force)


def main(args=None):
    rclpy.init(args=args)
    node = DrillArmBridge()
    # Multi-threaded so that STOP/ESTOP and cancel are handled while an action runs.
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._running = False
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
