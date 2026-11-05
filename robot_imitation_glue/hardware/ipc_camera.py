"""This file implements a multiprocess pub-sub for an airo-mono RGB camera, and for an RGB-D camera (the colour frame
plus the depth map aligned to it, in metres).

This requires you to install the airo-camera-toolkit, which you can do by following the instructions here:
https://github.com/airo-ugent/airo-mono
"""

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from airo_camera_toolkit.interfaces import DepthCamera, RGBCamera
from airo_camera_toolkit.utils.image_converter import ImageConverter
from airo_ipc.cyclone_shm.idl_shared_memory.base_idl import BaseIdl
from airo_ipc.cyclone_shm.patterns.ddsreader import DDSReader
from airo_ipc.cyclone_shm.patterns.sm_reader import SMReader
from airo_ipc.framework.framework import IpcKind
from airo_ipc.framework.node import Node
from airo_typing import (
    CameraIntrinsicsMatrixType,
    CameraResolutionType,
    NumpyDepthMapType,
    NumpyFloatImageType,
    NumpyIntImageType,
)
from cyclonedds.domain import DomainParticipant
from cyclonedds.idl import IdlStruct
from loguru import logger


@dataclass
class ResolutionIdl(IdlStruct):
    """We will send the resolution (and fps) of the webcam over DDS: we need to define an IDL struct for this."""

    width: int
    height: int
    fps: float


@dataclass
class RGBFrame(BaseIdl):
    """We will send the RGB frames over shared memory: we need to derive from BaseIdl."""

    timestamp: np.ndarray
    rgb: np.ndarray
    intrinsics: np.ndarray

    @staticmethod
    def with_resolution(width: int, height: int):
        """We may not know the resolution of the webcam when we create the frame, so we need a factory method."""
        return RGBFrame(
            rgb=np.zeros((height, width, 3), dtype=np.uint8), intrinsics=np.zeros((3, 3)), timestamp=np.zeros((1,))
        )


@dataclass
class RGBDFrame(BaseIdl):
    """An RGB frame with the depth map (metres, float32, aligned to the colour frame)."""

    timestamp: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray

    @staticmethod
    def with_resolution(width: int, height: int):
        return RGBDFrame(
            rgb=np.zeros((height, width, 3), dtype=np.uint8),
            depth=np.zeros((height, width), dtype=np.float32),
            intrinsics=np.zeros((3, 3)),
            timestamp=np.zeros((1,)),
        )


class RGBCameraPublisher(Node):
    """The publisher will open the webcam and publish the resolution and frame in a loop."""

    def __init__(self, camera_creation_fn, rgb_topic_name, resolution_topic_name, update_frequency, verbose=False):
        self._camera_creation_fn = camera_creation_fn
        self._camera: Optional[RGBCamera] = None
        self._rgb_topic_name = rgb_topic_name
        self._resolution_topic_name = resolution_topic_name

        super().__init__(update_frequency, verbose)

    def _setup(self):
        logger.info("Opening camera.")
        self._camera = self._camera_creation_fn()
        assert isinstance(self._camera, RGBCamera), "Camera creation function must return an instance of RGBCamera"

        logger.info("Getting resolution.")
        width, height = self._camera.resolution

        logger.info("Registering publishers.")
        self._register_publisher(self._resolution_topic_name, ResolutionIdl, IpcKind.DDS)
        self._register_publisher(self._rgb_topic_name, self._empty_frame(width, height), IpcKind.SHARED_MEMORY)

    def _empty_frame(self, width, height):
        return RGBFrame.with_resolution(width, height)

    def _frame(self):
        return RGBFrame(
            rgb=self._camera.retrieve_rgb_image_as_int(),
            intrinsics=self._camera.intrinsics_matrix(),
            timestamp=np.array([time.time()]),
        )

    def _step(self):
        """The _step method is called in a loop by the Node superclass."""
        self._camera.grab_images()
        self._publish(
            self._resolution_topic_name,
            ResolutionIdl(width=self._camera.resolution[0], height=self._camera.resolution[1], fps=self._camera.fps),
        )
        self._publish(self._rgb_topic_name, self._frame())

    def _teardown(self):
        pass


class RGBDCameraPublisher(RGBCameraPublisher):
    """Publishes the colour frame and the depth map aligned to it (the camera must be an RGB and a depth camera, e.g.
    airo's Realsense with enable_depth=True, which aligns depth to colour)."""

    def _setup(self):
        super()._setup()
        assert isinstance(self._camera, DepthCamera), "Camera creation function must return a depth camera"

    def _empty_frame(self, width, height):
        return RGBDFrame.with_resolution(width, height)

    def _frame(self):
        return RGBDFrame(
            rgb=self._camera.retrieve_rgb_image_as_int(),
            depth=np.asarray(self._camera.retrieve_depth_map(), dtype=np.float32),
            intrinsics=self._camera.intrinsics_matrix(),
            timestamp=np.array([time.time()]),
        )


class RGBCameraSubscriber(RGBCamera):
    _FRAME = RGBFrame

    def __init__(self, resolution_topic: str, rgb_topic: str):
        super().__init__()

        self._cyclone_dp = DomainParticipant()
        self._reader_resolution = DDSReader(self._cyclone_dp, resolution_topic, ResolutionIdl)
        # Wait for the first resolution message.
        resolution = None
        while resolution is None:
            resolution = self._reader_resolution()
            logger.info("Did not yet receive resolution message. Sleeping for 1s...")
            time.sleep(1)
        self._resolution = (resolution.width, resolution.height)
        self._fps = resolution.fps
        self._reader_rgb = SMReader(
            self._cyclone_dp, rgb_topic, self._FRAME.with_resolution(resolution.width, resolution.height)
        )

    @property
    def resolution(self) -> CameraResolutionType:
        return self._resolution

    @property
    def fps(self) -> float:
        """fps of the published camera, the subscriber itself is read at the rate of its caller."""
        return self._fps

    def retrieve_rgb_image(self) -> NumpyFloatImageType:
        return ImageConverter.from_numpy_int_format(self._rgb).image_in_numpy_format

    def retrieve_rgb_image_as_int(self) -> NumpyIntImageType:
        return self._rgb

    def intrinsics_matrix(self) -> CameraIntrinsicsMatrixType:
        return self._intrinsics_matrix

    def get_timestamp(self) -> float:
        """Get the timestamp of the current image."""
        return self._timestamp

    def grab_images(self) -> None:
        frame = self._reader_rgb()
        if frame is not None:
            self._rgb = frame.rgb  # Already copied in the SMReader.
            self._intrinsics_matrix = frame.intrinsics

            self._timestamp = frame.timestamp[0].item()
            self._store(frame)

    def _store(self, frame):
        pass


class RGBDCameraSubscriber(RGBCameraSubscriber):
    """Reads an RGBDCameraPublisher: the latest colour frame and its aligned depth map (metres)."""

    _FRAME = RGBDFrame

    def _store(self, frame):
        self._depth = frame.depth

    def retrieve_depth_map(self) -> NumpyDepthMapType:
        return self._depth


class CameraFactory:
    def create_camera():
        # return OpenCVVideoCapture(resolution=(1920, 1080),  fps=30,intrinsics_matrix=np.eye(3))
        from airo_camera_toolkit.cameras.realsense.realsense import Realsense

        return Realsense(resolution=Realsense.RESOLUTION_1080, fps=30)


if __name__ == "__main__":
    import cv2

    TOPIC_RGB = "webcam_rgb"
    TOPIC_RESOLUTION = "webcam_resolution"
    logger.info("Creating publisher.")

    publisher = RGBCameraPublisher(CameraFactory.create_camera, TOPIC_RGB, TOPIC_RESOLUTION, 100, True)
    logger.info("Starting publisher.")
    publisher.start()

    logger.info("Creating subscriber.")
    subscriber = RGBCameraSubscriber(TOPIC_RESOLUTION, TOPIC_RGB)

    cv2.namedWindow("Webcam", cv2.WINDOW_NORMAL)

    while True:
        subscriber.grab_images()
        rgb = subscriber.retrieve_rgb_image_as_int()
        image_timestamp = subscriber.get_timestamp()
        current_time = time.time()
        logger.debug(
            f"Timestamp: {image_timestamp}, Current time: {current_time}, Diff: {current_time - image_timestamp}"
        )
        rgb_cv = ImageConverter.from_numpy_int_format(rgb).image_in_opencv_format

        cv2.imshow("Webcam", rgb_cv)
        key = cv2.waitKey(1)
        if key == ord("q"):
            logger.info("Stopping...")
            break

    publisher.stop()
    cv2.destroyAllWindows()
