"""Mirror a connected UR5e and plan a parallel DRY RUN from each real clutch."""

from .controllers import TeleopController


class ConnectedPreview:
    def __init__(self):
        self.payload = None
        self.comparison_status = None
        self._planner = None
        self._q = None
        self._speed_feedback = None

    def read_feedback(self, arm):
        """Capture feedback before this tick sends its motion command."""
        if arm.dry_run:
            self._planner = None
        self.payload = arm.backend.payload()
        self._speed_feedback = None if arm.dry_run else arm.backend.tcp_speed_feedback()
        # In joint mode the controller already reads q when it reads the TCP.
        self._q = None if arm.joint_space else arm.backend.joints()

    def plan_comparison(self, arm, sample, now, *, scale, values):
        if arm.dry_run:
            self._planner = None
            return
        plan = self._planner
        if plan is None or (plan.command_mode, plan.control_law) != (arm.command_mode, arm.control_law):
            self._planner = plan = TeleopController(None, dry_run=True, command_mode=arm.command_mode,
                                                   control_law=arm.control_law)
        # Replaying the robot's target here would inherit its measured-position lead
        # limit. Give the DRY controller the original sample and the same tick time.
        plan.plan(sample, now, measured=arm.measured, measured_joints=arm.measured_joints,
                  scale=scale, values=values)

    def render(self, view, arm, width, *, return_joints=None):
        q = self.measured_joints(arm)
        plan = self._planner if not arm.dry_run and arm.active else None
        gains = None
        if arm.active and arm.control_law == "impedance":
            gains = arm.backend.get_impedance_gains("joint" if arm.joint_space else "eef")
        stamp, twist = self._speed_feedback or (None, None)
        admittance_settings = None
        force = None
        if arm.active and arm.control_law == "admittance":
            admittance_settings = arm.backend.get_impedance_gains("admittance")
            if not arm.dry_run:
                # Replay exactly the force used to generate this tick's velocity.
                stamp, twist, force = arm.backend.admittance_observation or (None, None, None)
        view.update(q=q, measured_tcp=arm.measured, dry_run=arm.dry_run,
                    target=arm.target if arm.dry_run else None,
                    joint_target=return_joints if return_joints is not None else (arm.joint_target if arm.dry_run else None),
                    gripper_width_mm=width, preview_gains=gains if arm.dry_run else None,
                    preview_delta=arm.dry_run and gains is not None and arm.target_from_device,
                    payload=self.payload, actual_tcp_speed=twist, feedback_timestamp=stamp,
                    comparison_target=plan.target if plan else None,
                    comparison_joints=plan.joint_target if plan else None,
                    comparison_gains=gains if plan else None,
                    comparison_delta=plan.target_from_device if plan else False,
                    admittance_settings=admittance_settings, replay_force=force)
        self.comparison_status = view.speed_comparison()

    def measured_joints(self, arm):
        return arm.measured_joints if arm.joint_space else self._q

    def panel_status(self):
        payload = None
        if self.payload is not None:
            payload = {"mass_kg": self.payload.mass_kg, "cog_m": self.payload.cog_m}
        return {"tool_payload": payload, "speed_comparison": self.comparison_status}
