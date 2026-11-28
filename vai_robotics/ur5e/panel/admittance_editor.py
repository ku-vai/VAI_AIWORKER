"""Settings shared by the three translational axes."""

from PyQt5.QtWidgets import QDoubleSpinBox, QFormLayout, QPushButton, QWidget

from ..admittance import AdmittanceSettings, SETTING_RANGES
from .widgets import disclosure_button


class AdmittanceEditor:
    def __init__(self, layout, submit):
        self.toggle = disclosure_button("TCP Admittance · XYZ")
        layout.addWidget(self.toggle)
        self.body = QWidget()
        layout.addWidget(self.body)
        form = QFormLayout(self.body)
        self.fields = {}
        self.confirmed = AdmittanceSettings().as_dict()
        units = {"mass": "Virtual Mass (kg)", "damping": "Damping (N·s/m)",
                 "stiffness": "Stiffness (N/m)", "deadband": "Force Deadband (N)"}
        for key, label in units.items():
            box = QDoubleSpinBox()
            box.setRange(*SETTING_RANGES[key])
            box.setDecimals(2)
            box.setValue(self.confirmed[key])
            box.setAccessibleName(label)
            box.valueChanged.connect(self._edited)
            form.addRow(label, box)
            self.fields[key] = box
        self.apply = QPushButton("Apply Settings")
        self.apply.clicked.connect(lambda: submit("admittance", self.values()))
        form.addRow(self.apply)
        self.toggle.toggled.connect(self.body.setVisible)
        self.body.hide()
        self._edited()

    def values(self):
        return {key: box.value() for key, box in self.fields.items()}

    def _edited(self):
        self.apply.setEnabled(self.values() != self.confirmed)

    def configure(self, visible):
        self.toggle.setVisible(visible)
        if not visible:
            self.toggle.setChecked(False)

    def result(self, gains):
        if gains is not None:
            self.confirmed = AdmittanceSettings.from_dict(gains).as_dict()
        self._edited()
