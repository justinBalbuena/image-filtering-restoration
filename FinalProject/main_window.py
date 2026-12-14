import os
import sys

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QPointF, QObject, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QMainWindow, QGraphicsView, QGraphicsScene,
                               QGraphicsPixmapItem, QGraphicsItem, QDockWidget, QLabel, QComboBox,
                               QMenu, QMessageBox, QFileDialog)

from FinalProject.operations import OPERATION_GROUPS
from FinalProject.parameter_dialog import ParameterDialog
from FinalProject.rgb_handling import apply_filter_to_RGB_image
from FinalProject.image_stats import (get_mean_and_std_of_image_array, get_RMSE_between_two_arrays,
                                      get_PSNR_between_two_arrays)

def load_image_array(path):
    """
    Loads an image file as a numpy array
        - 2D for grayscale images
        - rows x cols x 3 for rgb colored images
    :param path:
    :return:
    """

    pil_img = Image.open(path)
    if pil_img.mode in ("L", "I;16", "1"):
        return np.array(pil_img.convert("L"))
    return np.array(pil_img.convert("RGB"))

def array_to_pixmap(array):
    """
    Converts a uint8 numpy image array into a QPixmap that Qt can draw
    :param array:
    :return:
    """

    array = np.ascontiguousarray(array)
    rows, cols = array.shape[:2]
    if array.ndim == 2:
        qimage = QImage(array.data, cols, rows, cols, QImage.Format.Format_Grayscale8)
    else:
        qimage = QImage(array.data, cols, rows, 3*cols, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())



# ===== Sets up the rules and info contained for images on the canvas ===== #
class ImageItem(QGraphicsPixmapItem):
    """
    Ensures that a picture on the canvas contains the data related to its numpy array and a name
    (basically adding some metadata that it can hold)
    """
    def __init__(self, array, name, original=None, original_name=None):
        super().__init__(array_to_pixmap(array))
        self.array = array
        self.name = name
        self.original = original # the clean image that this one was made from
        self.original_name = original_name
        self.stats_text = None
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable) # makes the item (or image) movable
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable) # makes the item (or image) selectable or clickable
# ========================================================================= #

# =========== The Canvas Itself (and its ability to take drag dropped files) =========== #
class ImageCanvas(QGraphicsView):
    def __init__(self, scene, on_files_dropped, on_image_right_clicked):
        super().__init__(scene)
        self.setAcceptDrops(True)
        self.on_files_dropped = on_files_dropped
        self.on_image_right_clicked = on_image_right_clicked

    def dragEnterEvent(self, event, /):
        # called when something is dragged into the canvas, but will only accept files
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event, /):
        # called while the item (file) is dragged around inside the canvas
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event, /):
        # called when the left mouse button click is released, turning the dropped files into paths
        paths = [url.toLocalFile() for url in event.mimeData().urls()]
        drop_position = self.mapToScene(event.position().toPoint())
        self.on_files_dropped(paths, drop_position)
        event.acceptProposedAction()

    def contextMenuEvent(self, event, /):
        # called on a right click, finds the image under the mouse (if any) and lets the main window show the menu
        item = self.itemAt(event.pos())
        if isinstance(item, ImageItem):
            self.on_image_right_clicked(item, event.globalPos())
# ====================================================================================== #

# ===== Runs one operation on a background thread, so the window doesn't freeze ===== #
class OperationWorker(QObject):
    finished = Signal(object, object)   # (result image, info about where/how to place it)
    failed = Signal(str, object)        # (error message, info)

    def __init__(self, func, image_array, mode, params, info):
        super().__init__()
        self.func = func
        self.image_array = image_array
        self.mode = mode
        self.params = params
        self.info = info    # result name, position, original image... (used by the GUI thread afterwards)

    def run(self):
        """Runs on the background thread: only computes, never touches the window."""
        try:
            result = apply_filter_to_RGB_image(self.image_array, self.func, self.mode, **self.params)
            self.finished.emit(result, self.info)
        except Exception as error:
            self.failed.emit(str(error), self.info)
# ================================================================================== #

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CMPG767 Image Filtering")
        self.resize(1400, 850)

        # ===== Center: canvas where images will be placed ===== #
        self.scene = QGraphicsScene()
        self.running_jobs = []  # (thread, worker) pairs that are still running | keeps a reference to each running thread
        self.scene.setSceneRect(0, 0, 4000, 3000)  # a big area to place images in
        self.view = ImageCanvas(self.scene, self.load_dropped_files, self.show_image_menu)
        self.setCentralWidget(self.view)

        # ===== Top: menus ===== #
        menu_bar = self.menuBar()
        self.file_menu = menu_bar.addMenu("File")
        self.noise_menu = menu_bar.addMenu("Noise")
        self.filter_menu = menu_bar.addMenu("Filters")
        self.edge_menu = menu_bar.addMenu("Edge Detection")

        # ===== Top Toolbar Panel: toolbar with the color mode selector ===== #
        toolbar = self.addToolBar("Options")
        toolbar.addWidget(QLabel(" Color mode: "))
        self.mode_box = QComboBox()
        self.mode_box.addItems(["luminosity", "rgb"])
        toolbar.addWidget(self.mode_box)

        # ===== Right Panel: statistics panel ===== #
        self.stats_label = QLabel("Click an image to see its statistics.")
        self.stats_label.setAlignment(Qt.AlignTop)
        self.stats_label.setWordWrap(True)
        stats_dock = QDockWidget("Image Statistics", self)
        stats_dock.setWidget(self.stats_label)
        stats_dock.setMinimumWidth(260)
        self.addDockWidget(Qt.RightDockWidgetArea, stats_dock)
        self.scene.selectionChanged.connect(self.update_statistics_panel)

        # ===== Bottom Panel: status bar for messages ===== #
        self.statusBar().showMessage("Drag images onto the canvas to start.")

    def add_image(self, array, name, position, original=None, original_name=None):
        """
        Puts an image array on the canvas at the position you dragged the file on
        """

        item = ImageItem(array, name, original, original_name)
        item.setPos(position)
        self.scene.addItem(item)
        kind = "grayscale" if array.ndim == 2 else "color"
        self.statusBar().showMessage(f"Loaded {name} ({array.shape[1]}x{array.shape[0]}, {kind})")

    def load_dropped_files(self, paths, position):
        """
        Called by the canvas with the dropped file paths and where they were dropped
        """

        for path in paths:
            try:
                array = load_image_array(path)
            except Exception:
                self.statusBar().showMessage(f"Could not open {os.path.basename(path)} as an image")
                continue
            self.add_image(array, os.path.basename(path), position)
            position += QPointF(array.shape[1] + 20,
                                0)  # if several files are dragged on, place them next to eachother 20 pixels to the right from the previous one

    # ======================= right-click menu ======================= #
    def show_image_menu(self, item, screen_position):
        """
        Bulds the popup menu for images that get right clicked
        Rmove, Save As, and one submenu per group in operations..py
        """

        item.setSelected(True)
        menu = QMenu(self)

        for group_name, operations in OPERATION_GROUPS.items():
            submenu = menu.addMenu(group_name)
            for operation in operations:
                action = submenu.addAction(operation.name)
                action.triggered.connect(lambda checked=False, op=operation: self.run_operation(item, op))

        menu.addSeparator()
        menu.addAction("Save As...").triggered.connect(lambda: self.save_image(item))
        menu.addAction("Remove").triggered.connect(lambda: self.remove_image(item))

        menu.exec(screen_position) # shows the menu and waits until the user picks something

    def run_operation(self, item, operation):
        params = {}
        if operation.params:
            dialog = ParameterDialog(operation, item.name, self)
            if dialog.exec() != ParameterDialog.Accepted:  # Users pressed cancel
                return
            params = dialog.get_values()

        mode = self.mode_box.currentText()

        # remember everything needed to place the result now, in case the image is moved or removed meanwhile
        if item.original is None:
            original, original_name = item.array, item.name
        else:
            original, original_name = item.original, item.original_name

        thread = QThread()
        info = {
            "operation_name": operation.name,
            "result_name": f"{item.name} - {operation.name}",
            "position": item.pos() + QPointF(item.array.shape[1] + 20, 0),
            "original": original,
            "original_name": original_name,
            "thread": thread,
        }
        worker = OperationWorker(operation.func, item.array, mode, params, info)
        info["worker"] = worker
        worker.moveToThread(thread)

        # methods of the window (not lambdas), so Qt runs them on the GUI thread
        thread.started.connect(worker.run)
        worker.finished.connect(self.on_operation_finished)
        worker.failed.connect(self.on_operation_failed)

        self.running_jobs.append(info)
        thread.start()
        self.statusBar().showMessage(f"Running {operation.name} on {item.name} ({mode})... "
                                     f"({len(self.running_jobs)} running)")

    def on_operation_finished(self, result, info):
        """Runs on the GUI thread when a background operation is done."""
        self.add_image(result, info["result_name"], info["position"], info["original"], info["original_name"])
        self.job_done(info)

    def on_operation_failed(self, message, info):
        """Runs on the GUI thread when a background operation raised an error."""
        QMessageBox.critical(self, "Error", f"{info['operation_name']} failed:\n{message}")
        self.job_done(info)

    def job_done(self, info):
        """Stops the finished job's thread and frees it."""
        thread, worker = info["thread"], info["worker"]
        thread.quit()
        thread.wait()           # the work is already done, so this returns right away
        worker.deleteLater()
        thread.deleteLater()
        self.running_jobs.remove(info)
        self.statusBar().showMessage("Done." if not self.running_jobs else f"{len(self.running_jobs)} still running...")

    def update_statistics_panel(self):
        """
        Gets called by QT whenever the selection on teh canvas changes
        """

        selected = self.scene.selectedItems()
        if not selected:
            self.stats_label.setText("Click an image to see its statistics")
            return

        item = selected[0]
        if item.stats_text is None: #  first click on an image, computes and saves the stats of it
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                item.stats_text = self.build_statistics_text(item)
            finally:
                QApplication.restoreOverrideCursor()
        self.stats_label.setText(item.stats_text)

    def build_statistics_text(self, item):
        array = item.array
        rows, cols = array.shape[:2]
        lines = [
            f"<b>{item.name}</b>",
            f"Size: {cols} x {rows}",
            f"Type: {'grayscale' if array.ndim == 2 else 'color (RGB)'}",
            ""
        ]

        mean, std = get_mean_and_std_of_image_array(array)
        lines += [f"Mean: {mean:.2f}", f"Standard Deviation: {std:.2f}"]

        if array.ndim == 3: # rgb
            lines.append("")
            for c, channel_name in enumerate(["Red", "Green", "Blue"]):
                ch_mean, ch_std = get_mean_and_std_of_image_array(array[:, :, c])
                lines.append(f"{channel_name}: MEAN {ch_mean:.2f}, STD: {ch_std:.2f}")

        if item.original is not None and item.original.shape == array.shape:
            lines += ["", f"<b>Compared with {item.original_name}<b>"]
            rmse = get_RMSE_between_two_arrays(item.original, array)
            lines.append(f"RMSE: {rmse:.2f}")
            if rmse == 0:
                lines.append("PSNR: ∞ (identical images)")
            else:
                lines.append(f"PSNR: {get_PSNR_between_two_arrays(item.original, array):.2f} dB")

        return "<br>".join(lines)



    def remove_image(self, item):
        self.scene.removeItem(item)
        self.statusBar().showMessage(f"Removed {item.name}")

    def save_image(self, item):
        path, _ = QFileDialog.getSaveFileName(self, "Save Image", "/outputs/result.tif", "Images (*tif *.png *.bmp *.jpg)")
        if path:
            Image.fromarray(item.array).save(path)
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}")

    def closeEvent(self, event):
        # wait for background jobs to finish before the window (and its threads) are deleted
        for info in list(self.running_jobs):
            info["thread"].quit()
            info["thread"].wait()
        self.scene.selectionChanged.disconnect(self.update_statistics_panel)
        super().closeEvent(event)

# ================================================= #



if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())