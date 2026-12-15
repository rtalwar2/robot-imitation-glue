# Vendored: airo-ipc sm_reader.py (airo-ugent/airo-ipc @6609610) with Thomas Van Ackere's reader fix (~/airo_ipc_fix,
# 2026-12-14): a reader that fails to attach (e.g. EMFILE) never unlinks the writer's shared memory and leaks no fds;
# waiting for a writer times out (WriterTimeoutError). Kept here because airo-ipc is an upstream submodule; drop this
# file once the fix is upstream (test_finger_shm's stock xfails then start failing).

"""
This module provides classes to read data from shared memory using Cyclone DDS.

Classes:
    SharedMemoryNoResourceTracker: Read-side attach to an existing shared memory segment (never unlinks it).
    SMBufferReadField: Manages a numpy array backed by shared memory.
    SMReader: Reads shared memory buffers using DDS for synchronization.
"""

import atexit
import mmap
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from cyclonedds.domain import DomainParticipant
from loguru import logger

from airo_ipc.cyclone_shm.idl.defaults.buffer_nr import BufferNrSample
from airo_ipc.cyclone_shm.idl_shared_memory.base_idl import BaseIdl
from airo_ipc.cyclone_shm.patterns.ddsreader import DDSReader

SHM_DIR = "/dev/shm"  # where POSIX shm_open() names live on Linux
DEFAULT_WRITER_TIMEOUT_S = 60.0


class WaitingForFirstMessageException(Exception):
    pass


class WriterTimeoutError(RuntimeError):
    """No Shared Memory Writer published a buffer number within the reader's timeout."""


class SharedMemoryNoResourceTracker:
    """
    Read-side attach to an existing POSIX shared memory segment.

    This deliberately does not use multiprocessing.shared_memory.SharedMemory: its __init__ unlinks the
    segment when mapping it fails (`except OSError: self.unlink()`, CPython 3.12). A reader that ran out
    of file descriptors (EMFILE in the mmap's dup) therefore deleted the *writer's* segment, after which
    every new reader failed with FileNotFoundError. Here a failure only closes what this reader opened.

    The segment is never registered with the resource_tracker either, so nothing unlinks it at exit.
    """

    def __init__(self, name: str) -> None:
        """
        Attach to the segment.

        Args:
            name (str): The name of the existing shared memory block to attach to (without leading slash).
        """
        self.name = name
        self._mmap: Optional[mmap.mmap] = None
        self._buf: Optional[memoryview] = None
        fd = os.open(os.path.join(SHM_DIR, name), os.O_RDWR)
        try:
            if sys.version_info >= (3, 13):
                self._mmap = mmap.mmap(fd, 0, trackfd=False)  # keeps no fd at all
            else:
                self._mmap = mmap.mmap(fd, 0)  # keeps one dup'ed fd
        finally:
            os.close(fd)
        self.size = len(self._mmap)
        self._buf = memoryview(self._mmap)

    def close(self) -> None:
        """Unmap the segment (idempotent). Never unlinks: the writer owns it.

        Raises:
            BufferError: if a numpy view of the buffer is still alive.
        """
        if self._buf is not None:
            self._buf.release()
            self._buf = None
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None

    @property
    def buf(self) -> Union[memoryview, None]:
        """Return the buffer interface to the shared memory."""
        return self._buf


class SMBufferReadField:
    """
    Manages a numpy array backed by shared memory for reading.

    This class attaches to a shared memory segment and creates a numpy array
    that uses the shared memory as its buffer.
    """

    def __init__(self, name: str, shape: Tuple[int, ...], dtype: Any):
        """
        Initialize the shared memory buffer field.

        Args:
            name (str): The name of the shared memory block.
            shape (tuple): The shape of the numpy array.
            dtype (numpy.dtype): The data type of the numpy array.
        """
        self.shm = SharedMemoryNoResourceTracker(name=name)
        try:
            self.shared_array: np.ndarray = np.ndarray(
                shape, dtype=dtype, buffer=self.shm.buf
            )
        except Exception:
            self.shm.close()  # e.g. a segment smaller than the template
            raise

        # Ensure the shared memory is properly closed when the program exits
        atexit.register(self.stop)

    def stop(self) -> None:
        """Close the shared memory segment (idempotent, never unlinks).

        Arrays obtained earlier from this field keep the mapping alive until they are garbage-collected.
        """
        atexit.unregister(self.stop)
        self.shared_array = np.empty(
            0
        )  # drop our own view so the mapping can be released
        try:
            self.shm.close()
        except BufferError:
            pass  # a caller still holds a view: the mapping goes when that view does


class SMReader:
    """
    Reads shared memory buffers using Cyclone DDS for synchronization.

    This class reads data from shared memory that is synchronized using DDS.
    It listens to a DDS topic for buffer numbers and reads the corresponding
    buffers from shared memory.
    """

    def __init__(
        self,
        domain_participant: DomainParticipant,
        topic_name: str,
        idl_dataclass: BaseIdl,
        nr_of_buffers: int = 3,
        writer_timeout: Optional[float] = DEFAULT_WRITER_TIMEOUT_S,
    ):
        """
        Initialize the shared memory reader.

        Args:
            domain_participant (DomainParticipant): The DDS domain participant.
            topic_name (str): The base name of the topic.
            idl_dataclass (BaseIdl): The template defining the buffer structure.
            nr_of_buffers (int): The number of shared memory buffers per field. Raise this value to lower the chance of data races. Lower values reduce memory usage at the risk of data races. This value should be synchronized between writers and readers.
            writer_timeout (float, optional): Seconds to wait for a writer before raising WriterTimeoutError.
                None waits indefinitely (the old behaviour).

        Raises:
            WriterTimeoutError: If no writer published within writer_timeout.
            OSError: If a segment cannot be attached (already attached segments are closed again).
        """
        self.domain_participant = domain_participant
        self.topic_name = topic_name
        self.buffer_template = idl_dataclass
        self.nr_of_buffers = nr_of_buffers
        self.buffers: List[Dict[str, SMBufferReadField]] = []

        # Create a DDS reader for buffer numbers
        self.buffer_nr_reader = DDSReader(
            domain_participant=domain_participant,
            topic_name=f"{topic_name}__buffer_nr",
            idl_dataclass=BufferNrSample,
        )
        # Wait for the writer to start publishing
        self.__wait_for_writer(timeout=writer_timeout)

        # Load the shared memory buffers
        self.buffers = self.__load_shared_memory()

    def __call__(self) -> BaseIdl:
        """
        Read the latest data from shared memory.
        No copy is made; the returned instance references the shared memory directly.
        You should copy the data immediately if you need to retain it.

        Returns:
            An instance of buffer_template.__class__ containing the data.

        Raises:
            WaitingForFirstMessageException: If no data is available yet.
        """
        buffer_nr_sample = self.buffer_nr_reader()
        if buffer_nr_sample is None:
            raise WaitingForFirstMessageException
        buffer = self.__buffer(buffer_nr_sample.nr)

        kwargs = {}
        for key, bufferfield in buffer.items():
            kwargs[key] = bufferfield.shared_array

        return self.buffer_template.__class__(**kwargs)

    def read_into(self, output_instance: BaseIdl) -> None:
        """
        Read the latest data from shared memory into the provided instance.
        This avoids allocating a new instance of the buffer template class,
        which can be a minor performance improvement in very high-frequency scenarios
        and reduce pressure on the garbage collector.

        No copy is made; the returned instance references the shared memory directly.
        You should copy the data immediately if you need to retain it.

        Args:
            output_instance (BaseIdl): An instance of the buffer template class to populate.

        Raises:
            WaitingForFirstMessageException: If no data is available yet.
        """
        buffer_nr_sample = self.buffer_nr_reader()
        if buffer_nr_sample is None:
            raise WaitingForFirstMessageException
        buffer = self.__buffer(buffer_nr_sample.nr)

        for key, bufferfield in buffer.items():
            setattr(output_instance, key, bufferfield.shared_array)

    def close(self) -> None:
        """Unmap all shared memory buffers of this reader (idempotent; the writer's segments are never unlinked).

        Data returned earlier by __call__/read_into must not be used after this.
        """
        buffers, self.buffers = self.buffers, []
        _close_fields(buffers)

    def __buffer(self, nr: int) -> Dict[str, SMBufferReadField]:
        if not self.buffers:
            raise RuntimeError(f"Shared Memory Reader {self.topic_name} is closed.")
        return self.buffers[nr]

    def __load_shared_memory(self) -> List[Dict[str, SMBufferReadField]]:
        """
        Load shared memory buffers based on the buffer template.

        If any segment cannot be attached, the ones attached so far are closed again (no fd leak) and
        the error is raised. The writer's segments are never unlinked.

        Returns:
            list: A list of dictionaries, each containing buffer fields.
        """
        # Initialize a list to hold buffers for each buffer index
        buffers: List[Dict[str, SMBufferReadField]] = [
            {} for _ in range(self.nr_of_buffers)
        ]

        try:
            # Iterate over each field defined in the buffer template
            for name, shape, dtype, nbytes in self.buffer_template.get_fields():
                # For each buffer index, create a shared memory field
                for buffer_idx in range(self.nr_of_buffers):
                    buffers[buffer_idx][name] = SMBufferReadField(
                        f"{self.topic_name}.{name}.buffer_{buffer_idx}",
                        shape,
                        dtype,
                    )
        except BaseException:
            _close_fields(buffers)
            raise
        return buffers

    def __wait_for_writer(
        self,
        timeout: Optional[float] = DEFAULT_WRITER_TIMEOUT_S,
        warn_every: int = 60,
    ) -> None:
        """
        Wait for the DDS writer to start publishing buffer numbers.

        Logs at most one warning per wait when a timeout is set (after warn_every seconds, or halfway
        through a shorter timeout). Without a timeout the warnings back off: warn_every, 2x, 4x, ...

        Args:
            timeout (float, optional): The maximum time to wait in seconds. If None, wait indefinitely.
            warn_every (int): Seconds before the (first) warning message.

        Raises:
            WriterTimeoutError: If the writer does not start within the timeout period.
        """
        t0 = time.time()
        warn_at = warn_every if timeout is None else min(warn_every, timeout / 2)
        while self.buffer_nr_reader() is None:
            waited = time.time() - t0
            if timeout is not None and waited >= timeout:
                raise WriterTimeoutError(
                    f"Shared Memory Reader {self.topic_name} timed out after {timeout:g} s "
                    f"waiting for a Shared Memory Writer."
                )
            if warn_at is not None and waited > warn_at:
                warning_msg = (
                    f"Shared Memory Reader {self.topic_name} has been "
                    f"waiting for Shared Memory Writer for {waited:.0f} seconds. "
                )
                if timeout is None:
                    warning_msg += "No timeout defined; will wait indefinitely."
                    warn_at *= 2
                else:
                    warning_msg += f"Will give up after {timeout:g} seconds."
                    warn_at = None
                logger.warning(warning_msg)

            # Sleep briefly to yield control and prevent busy waiting
            time.sleep(0.01)


def _close_fields(buffers: List[Dict[str, SMBufferReadField]]) -> None:
    for buffer in buffers:
        for field in buffer.values():
            field.stop()
