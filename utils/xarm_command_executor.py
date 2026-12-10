from xarm.wrapper import XArmAPI
import time


class XArmController:
    def __init__(self, ip):
        self.arm = XArmAPI(ip)
        time.sleep(1)
        self.arm.set_timeout(0)

        # Commands
        self.commands = {
            "move_object": ["move", "transfer", "relocate", "shift", "bring"],
            "pick_up": ["pick up", "grab", "lift", "collect", "take"],
            "place_object": ["place", "put", "set"],
            "go_home": ["go to home", "go home", "home", "start"],
            "go_up": ["go up", "up"],
            "go_ready": ["go ready", "ready"],
            "go_to": ["go to", "position", "go above"],
            "rotate_clockwise": ["rotate", "turn", "spin"]
        }

        # Objects
        self.objects = {
            "blue cube": {"position": (650, 50, 400), "orientation": (180, 0, 0), "height": 35, "close": 270},
            "yellow cube": {"position": (450, 100, 400), "orientation": (180, 0, 0), "height": 35, "close": 270},
            "green cube": {"position": (600, 150, 400), "orientation": (180, 0, 0), "height": 35, "close": 270},
            "white ball": {"position": (500, -150, 400), "orientation": (180, 0, 0), "height": 60, "close": 580},
            "battery": {"position": (600, -50, 400), "orientation": (180, 0, 0), "height": 15, "close": 100},
            "mouse": {"position": (420, -50, 400), "orientation": (180, 0, 0), "height": 30, "close": 570}
        }

        # Locations
        self.locations = {
            "bin": {"position": (0, 500, 400), "orientation": (180, 0, 48.5)},
            "box": {"position": (0, -500, 400), "orientation": (180, 0, -48.5)}
        }

        # Motion parameters
        self.speed = 100
        self.table_h = 160
        self.target_h = 250
        self.rotate_h = 20

    # ---------------- INIT ----------------
    def initialize(self):
        self.arm.motion_enable(True)
        self.arm.set_mode(0)
        self.arm.set_state(0)

        self.arm.set_gripper_enable(True)
        self.arm.set_gripper_speed(1000)
        time.sleep(1)

        print("READY")
        self.go_ready()

    def disconnect(self):
        self.arm.disconnect()

    # ---------------- DETECTION ----------------
    def detect_command(self, text):
        text = text.lower()
        for cmd, keywords in self.commands.items():
            if any(k in text for k in keywords):
                return cmd
        return None

    def detect_object(self, text):
        text = text.lower()
        for obj in self.objects:
            if obj in text:
                return obj
        return None

    def detect_location(self, text):
        text = text.lower()
        for loc in self.locations:
            if loc in text:
                return loc
        return None

    # ---------------- ACTIONS ----------------
    def move_object(self, obj_name, loc_name):
        if not obj_name or not loc_name:
            print("Invalid object or location!")
            return

        obj = self.objects[obj_name]
        loc = self.locations[loc_name]

        pos, rot, h, close = obj.values()
        loc_pos, loc_rot = loc["position"], loc["orientation"]

        print(f"Moving {obj_name} to {loc_name}...")

        self.arm.set_position(*pos, *rot, speed=self.speed, wait=True, timeout=120)
        self.arm.set_gripper_position(850, wait=True, timeout=120)

        self.arm.set_position(pos[0], pos[1], self.table_h + h / 3, *rot, speed=self.speed, wait=True, timeout=120)
        self.arm.set_gripper_position(close, wait=True, timeout=120)

        self.arm.set_position(*pos, *rot, speed=self.speed, wait=True, timeout=120)

        self.arm.set_position(*loc_pos, *loc_rot, speed=self.speed, wait=True, timeout=120)
        self.arm.set_position(loc_pos[0], loc_pos[1], loc_pos[2] - self.target_h, *loc_rot, speed=self.speed, wait=True, timeout=120)

        self.arm.set_gripper_position(850, wait=True, timeout=120)
        self.arm.set_position(*loc_pos, *loc_rot, speed=self.speed, wait=True, timeout=120)

    def pick_up(self, obj_name):
        if not obj_name:
            print("Invalid object!")
            return

        obj = self.objects[obj_name]
        pos, rot, h, close = obj.values()

        print(f"Picking up {obj_name}...")

        self.arm.set_position(*pos, *rot, speed=self.speed, wait=True, timeout=120)
        self.arm.set_gripper_position(850, wait=True)

        self.arm.set_position(pos[0], pos[1], self.table_h + h / 3, *rot, speed=self.speed, wait=True, timeout=120)
        self.arm.set_gripper_position(close, wait=True, timeout=120)

        self.arm.set_position(*pos, *rot, speed=self.speed, wait=True, timeout=120)

    def place_object(self, loc_name):
        if not loc_name:
            print("Invalid location!")
            return

        loc = self.locations[loc_name]
        loc_pos, loc_rot = loc["position"], loc["orientation"]

        print(f"Placing at {loc_name}...")

        self.arm.set_position(*loc_pos, *loc_rot, speed=self.speed, wait=True, timeout=120)
        self.arm.set_position(loc_pos[0], loc_pos[1], loc_pos[2] - self.target_h, *loc_rot, speed=self.speed, wait=True, timeout=120)

        self.arm.set_gripper_position(850, wait=True)
        self.arm.set_position(*loc_pos, *loc_rot, speed=self.speed, wait=True, timeout=120)

    def go_home(self):
        print("Going HOME...")
        self.arm.set_position(207, 0, 112, 180, 0, 0, speed=self.speed, wait=True, timeout=120)

    def go_up(self):
        print("Going UP...")
        self.arm.set_position(100, 100, 800, 180, 0, 0, speed=self.speed, wait=True, timeout=120)

    def go_ready(self):
        print("Getting READY...")
        self.arm.set_position(500, 0, 400, 180, 0, 0, speed=self.speed, wait=True, timeout=120)

    def go_to(self, obj_name=None, loc_name=None):
        if obj_name:
            obj = self.objects[obj_name]
            print(f"Going to {obj_name}...")
            self.arm.set_position(*obj["position"], *obj["orientation"], speed=self.speed, wait=True, timeout=120)
        elif loc_name:
            loc = self.locations[loc_name]
            print(f"Going to {loc_name}...")
            self.arm.set_position(*loc["position"], *loc["orientation"], speed=self.speed, wait=True, timeout=120)
        else:
            print("Invalid target!")

    def rotate_clockwise(self, obj_name):
        if not obj_name:
            print("Invalid object!")
            return

        obj = self.objects[obj_name]
        pos, rot, h, close = obj.values()

        print(f"Rotating {obj_name}...")

        self.arm.set_position(*pos, *rot, speed=self.speed, wait=True, timeout=120)
        self.arm.set_gripper_position(850, wait=True, timeout=120)

        self.arm.set_position(pos[0], pos[1], self.table_h + h / 3, *rot, speed=self.speed, wait=True, timeout=120)
        self.arm.set_gripper_position(close, wait=True, timeout=120)

        self.arm.set_position(pos[0], pos[1], self.table_h + h / 3 + self.rotate_h, *rot, speed=self.speed, wait=True, timeout=120)
        self.arm.set_position(pos[0], pos[1], self.table_h + h / 3 + self.rotate_h,
                              rot[0], rot[1], rot[2] - 90, speed=self.speed, wait=True, timeout=120)

        self.arm.set_position(pos[0], pos[1], self.table_h + h / 3,
                              rot[0], rot[1], rot[2] - 90, speed=self.speed, wait=True, timeout=120)

        self.arm.set_gripper_position(850, wait=True, timeout=120)
        self.arm.set_position(*pos, *rot, speed=self.speed, wait=True, timeout=120)

    # ---------------- EXECUTION ----------------
    def execute(self, speech_input):
        command = self.detect_command(speech_input)
        obj = self.detect_object(speech_input)
        loc = self.detect_location(speech_input)

        print(f"Command: {command}, Object: {obj}, Location: {loc}")

        if command == 'move_object':
            self.move_object(obj, loc)
        elif command == 'pick_up':
            self.pick_up(obj)
        elif command == 'place_object':
            self.place_object(loc)
        elif command == 'go_home':
            self.go_home()
        elif command == 'go_up':
            self.go_up()
        elif command == 'go_ready':
            self.go_ready()
        elif command == 'go_to':
            self.go_to(obj, loc)
        elif command == 'rotate_clockwise':
            self.rotate_clockwise(obj)
        else:
            print("Unknown command!")
            
    def safe_execute(self, speech_input):
        """
        Executes a speech command safely:
        - Detects silent timeouts
        - Checks robot state
        - Disconnects if something goes wrong
        """
        try:
            self.execute(speech_input)

            # Check connection
            if not self.arm.connected:
                raise RuntimeError("Connection lost (timeout)")

        except Exception as e:
            print(f"[EXECUTION ERROR] {e}")
            self.disconnect()
            raise


# ---------------- MAIN ----------------
def main():
    robot = XArmController('192.168.1.210')
    robot.initialize()

    try:
        speech_input = "move the blue cube in the box"
        robot.safe_execute(speech_input)

    finally:
        if robot is not None:
            try:
                robot.disconnect()
                print("Disconnected cleanly.")
            except Exception as e:
                print(f"Error during disconnect: {e}")


if __name__ == "__main__":
    main()
