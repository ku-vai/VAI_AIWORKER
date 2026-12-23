"""UR5e contact-based pick and place primitives for the Google tabletop demos."""

import math


class ContactMotion:
    """Control only the gripper and Cartesian tip. Use no object identities or task goals."""

    def __init__(self, table):
        self.t = table
        self.p = table.p
        self.client = table.client

    def point(self, body, link):
        return self.p.getLinkState(body, link, physicsClientId=self.client)[0]

    def touched(self):
        t = self.t
        # Probe along the tool axis. With closed, empty jaws check the pads themselves.
        wrist = self.point(t.robot, 9)
        palm = self.point(t.grip, 0)
        length = math.dist(wrist, palm)
        if not length:
            return False
        end = [a + (b - a) / length for a, b in zip(wrist, palm)]
        hit = self.p.rayTest(wrist, end, physicsClientId=self.client)[0][0]
        if hit in (-1, 0, t.grip, t.robot):
            return False
        gap = math.dist(self.point(t.grip, 4), self.point(t.grip, 9)) - 0.047813
        subject = t.grip if gap < 0.01 else hit
        contacts = self.p.getContactPoints(bodyA=subject, physicsClientId=self.client)
        return any(other[2] != t.grip for other in contacts)

    def move(self, target, *, ticks=1):
        self.t.target = self.p.calculateInverseKinematics(
            self.t.robot, 10, target, self.t.orientation, maxNumIterations=100, physicsClientId=self.client
        )
        self.t._tick(ticks)

    def approach(self, target):
        for _ in range(1800):
            if math.dist(self.t.tip(), target) < 0.01:
                return
            self.move(target)
        raise ValueError("The requested position is unreachable or obstructed.")

    def run(self, pick, place, *, cap=False):
        t = self.t
        x, y, z = pick
        hover = (x, y, 0.2 if cap else 0.2 + z)
        a, b = place[:2]
        try:
            self.approach(hover)
            self.approach((x, y, 0.025 if cap else 0.03))
            t._fingers(True)
            t._tick(240)
            self.approach(hover)
            if cap:
                t._tick(50)
            self.approach((a, b, 0.15))
            for height_mm in range(149, 29, -1):
                if self.touched():
                    break
                self.move((a, b, height_mm * 0.001), ticks=3)
        finally:
            t._fingers(False)
        t._tick(240)
        self.approach((a, b, 0.2))
        self.approach((0, -0.5, 0.2))
