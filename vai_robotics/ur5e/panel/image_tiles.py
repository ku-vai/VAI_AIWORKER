"""Camera images and the 3D robot, side by side with the largest one on the left."""

from PyQt5.QtCore import QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QWidget


_STALE_S = .5
_GAP = 10
_RADIUS = 10


class ImageTile(QWidget):
    enlarged = pyqtSignal()

    def __init__(self, title, source):
        super().__init__()
        self.title, self.source = title, source
        self.recording = False
        self.stale = True
        self._image = self._pixels = None
        self.setMinimumSize(120, 90)
        self.setAccessibleName(title)
        self.setToolTip("두 번 클릭하면 크게 봅니다.")

    def update_image(self):
        pixels = self.source.read()
        age = self.source.age
        stale = age is None or age > _STALE_S
        if pixels is None and stale == self.stale:
            return
        self.stale = stale
        if pixels is not None:
            self._pixels = pixels  # QImage does not copy them.
            height, width, _ = pixels.shape
            self._image = QImage(pixels.data, width, height, 3 * width, QImage.Format_RGB888)
        self.update()

    def set_recording(self, recording):
        if recording != self.recording:
            self.recording = recording
            self.update()

    def mouseDoubleClickEvent(self, event):
        self.enlarged.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        shape = QPainterPath()
        shape.addRoundedRect(area, _RADIUS, _RADIUS)
        painter.fillPath(shape, QColor("#181b1f"))
        painter.save()
        painter.setClipPath(shape)
        if self._image is not None:
            size = self._image.size().scaled(area.size().toSize(), Qt.KeepAspectRatio)
            target = QRectF(0, 0, size.width(), size.height())
            target.moveCenter(area.center())
            painter.drawImage(target, self._image)
        if self.stale:
            painter.fillRect(area, QColor(16, 18, 21, 200))
            painter.setPen(QColor("#ffb86b" if self._image is not None else "#8b949e"))
            painter.drawText(area, Qt.AlignCenter, "영상이 끊겼습니다" if self._image is not None else "영상을 기다리는 중")
        painter.restore()
        self._draw_title(painter)
        if self.recording:
            painter.setPen(QPen(QColor("#f0524f"), 2))
            painter.drawPath(shape)

    def _draw_title(self, painter):
        font = QFont(self.font())
        font.setPointSizeF(font.pointSizeF() * .9)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        chip = QRect(12, 12, metrics.horizontalAdvance(self.title) + 18, metrics.height() + 8)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(16, 18, 21, 190))
        painter.drawRoundedRect(chip, 6, 6)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QColor("#e6e9ec"))
        painter.drawText(chip, Qt.AlignCenter, self.title)


class SceneTile(ImageTile):
    """Turn the 3D view with the mouse and zoom with the wheel."""

    def __init__(self, title, source, view):
        super().__init__(title, source)
        source.view = view
        self._from = None
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("끌어서 돌리고 휠로 확대합니다. 두 번 클릭하면 크게 봅니다.")

    def mousePressEvent(self, event):
        self._from = event.pos(), self.source.view

    def mouseMoveEvent(self, event):
        if self._from is None:
            return
        start, (azimuth, elevation, distance) = self._from
        moved = event.pos() - start
        self.source.view = azimuth - .4 * moved.x(), min(89., max(-89., elevation - .4 * moved.y())), distance

    def mouseReleaseEvent(self, event):
        self._from = None

    def wheelEvent(self, event):
        azimuth, elevation, distance = self.source.view
        self.source.view = azimuth, elevation, min(5., max(.4, distance * .999 ** event.angleDelta().y()))
        event.accept()


class ImageStage(QWidget):
    """One large 4:3 tile and the others stacked to its right."""

    def __init__(self, tiles):
        super().__init__()
        self.tiles = list(tiles)
        for tile in self.tiles:
            tile.setParent(self)
            tile.enlarged.connect(lambda tile=tile: self.enlarge(tile))
        self.setMinimumSize(560, 290)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_images)
        self._timer.start(33)

    def _update_images(self):
        for tile in self.tiles:
            tile.update_image()

    def enlarge(self, tile):
        i = self.tiles.index(tile)
        self.tiles[0], self.tiles[i] = self.tiles[i], self.tiles[0]
        self._arrange()

    def resizeEvent(self, event):
        self._arrange()

    def _proportions(self):
        """Return a and b, where the width is a * height + b. Both columns are equally high."""
        others = len(self.tiles) - 1
        return 4 / 3 * (1 + 1 / others), _GAP - 4 / 3 * _GAP * (others - 1) / others

    def height_for(self, width):
        ratio, extra = self._proportions()
        return int((width - extra) / ratio)

    def _arrange(self):
        others = len(self.tiles) - 1
        ratio, lost = self._proportions()
        height = min(self.height(), (self.width() - lost) / ratio)
        left = (self.width() - ratio * height - lost) / 2
        width = 4 / 3 * height
        self.tiles[0].setGeometry(QRectF(left, 0, width, height).toRect())
        small = (height - _GAP * (others - 1)) / others
        for i, tile in enumerate(self.tiles[1:]):
            tile.setGeometry(QRectF(left + width + _GAP, i * (small + _GAP), 4 / 3 * small, small).toRect())
