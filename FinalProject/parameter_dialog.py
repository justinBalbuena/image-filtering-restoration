from PySide6.QtWidgets import (QDialog, QFormLayout, QDialogButtonBox, QDoubleSpinBox, QSpinBox,
                               QPlainTextEdit, QPushButton, QVBoxLayout, QWidget, QFileDialog,
                               QMessageBox, QLabel)

from FinalProject.kernel_loading import parse_kernel_from_text, load_kernel_from_file

class ParameterDialog(QDialog):
    """
    Popup with one input field per parameter of an operation.
    After the user presses OK, get_values() returns {parameter name: value}.
    """

    def __init__(self, operation, image_name, parent=None):
        super().__init__(parent)
        self.setWindowTitle(operation.name)
        self.operation = operation
        self.inputs = {}                    # parameter name aka the widget the user types into

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"Image: {image_name}"))

        form = QFormLayout()
        for param in operation.params:
            widget = self.create_input(param)
            widget.setToolTip(param.tip)
            self.inputs[param.name] = widget
            form.addRow(param.label, widget)
        layout.addLayout(form)

        # ok/cancel buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.check_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def create_input(self, param):
        """Picks the right kind of input field for the parameter"""
        if param.kind == "int":
            box = QSpinBox()
            box.setRange(int(param.minimum), int(param.maximum))
            box.setValue(int(param.default))
            return box

        if param.kind == "float":
            box = QDoubleSpinBox()
            box.setDecimals(param.decimals)
            box.setRange(int(param.minimum), int(param.maximum))
            box.setSingleStep(param.step)
            box.setValue(int(param.default))
            return box

        if param.kind == "kernel":
            # text box for the 9 weights and a button to fill it from a .txt file
            container = QWidget()
            container_layout = QVBoxLayout(container)
            container_layout.setContentsMargins(0, 0, 0, 0)
            text_box = QPlainTextEdit(str(param.default))
            text_box.setFixedHeight(80)
            load_button = QPushButton("Load from file...")
            load_button.clicked.connect(lambda: self.load_kernel_into(text_box))
            container_layout.addWidget(text_box)
            container_layout.addWidget(load_button)
            container.text_box = text_box
            return container

        raise ValueError(f"Unknown parameter kind: {param.kind}")


    def load_kernel_into(self, text_box):
        path, _ = QFileDialog.getOpenFileName(self, "Load Kernel", "", "Text files (*.txt);;All Files (*)")
        if not path:
            return
        try:
            kernel = load_kernel_from_file(path)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Could not load Kernel", str(error))
            return
        # shows the loaded weights as 3 rows so the user can still edit them
        text_box.setPlainText("\n".join(" ".join(f"{w:g}" for w in row) for row in kernel))

    def check_and_accept(self):
        """Only closes the weights popup if every value is valid"""
        try:
            self.values = self.read_values()
        except ValueError as error:
            QMessageBox.warning(self, "Invalid Input", str(error))
            return
        self.accept()

    def read_values(self):
        values = {}
        for param in self.operation.params:
            widget = self.inputs[param.name]
            if param.kind == "kernel":
                values[param.name] = parse_kernel_from_text(widget.text_box.toPlainText())
            else:
                values[param.name] = widget.value()
        return values

    def get_values(self):
        return self.values














