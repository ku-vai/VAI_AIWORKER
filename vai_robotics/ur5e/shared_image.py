"""Show the newest image of another process without a queue that could hold up the sender."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np


DEFAULT_VIEW = 125., -18., 1.5  # azimuth, elevation, distance
_HEADER = np.dtype([("sequence", "u8"), ("stamp", "f8"), ("view", "f8", 3)])


class SharedImage:
    """One RGB image in a memory mapped file. One process writes it, another reads it.

    `view` goes the other way: the reader stores the azimuth, elevation and distance from which to draw a scene.
    """

    def __init__(self, path, shape, *, create=False):
        self.path, self.shape = Path(path), tuple(shape)
        size = _HEADER.itemsize + int(np.prod(self.shape))
        if create:
            with open(self.path, "wb") as file:
                file.truncate(size)
        self._header = np.memmap(self.path, _HEADER, "r+", shape=(1,))
        self._pixels = np.memmap(self.path, np.uint8, "r+", offset=_HEADER.itemsize, shape=self.shape)
        self._seen = 0

    def write(self, image):
        header = self._header[0]
        header["sequence"] += 1  # An odd number tells the reader that the image is incomplete.
        np.copyto(self._pixels, image)
        header["stamp"] = time.monotonic()
        header["sequence"] += 1

    def read(self):
        """Return an image that was not returned before, or None."""
        before = int(self._header[0]["sequence"])
        if before % 2 or before == self._seen:
            return None
        image = np.array(self._pixels)
        if int(self._header[0]["sequence"]) != before:
            return None  # It was overwritten meanwhile. The next call gets the new one.
        self._seen = before
        return image

    @property
    def age(self):
        """Seconds since the last image, or None before the first one."""
        header = self._header[0]
        return time.monotonic() - float(header["stamp"]) if header["sequence"] else None

    @property
    def view(self):
        return tuple(map(float, self._header[0]["view"]))

    @view.setter
    def view(self, value):
        self._header[0]["view"] = value


@contextmanager
def shared_images(shapes):
    """Create one image per name and remove the files at the end."""
    memory = Path("/dev/shm")  # A normal folder would write every image to the disk.
    with TemporaryDirectory(prefix="ur5e-images-", dir=memory if memory.is_dir() else None) as folder:
        yield {name: SharedImage(Path(folder) / name, shape, create=True) for name, shape in shapes.items()}
