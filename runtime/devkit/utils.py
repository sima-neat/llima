import logging
import os

from sima_lmm.devkit.cpp_ext import (
    CLI,
    WEB,
    ActionCheck,
    ZMQServer,
    connect_cpp,
    disconnect_cpp,
)
from sima_lmm.logging import sima_log_info


def connect(log_level: int | str):
    if isinstance(log_level, str):
        log_level = logging.getLevelNamesMapping()[log_level]
    assert isinstance(log_level, int)

    connect_cpp([], "run.cpp.log", log_level)
    sima_log_info("MLA runtime connected")


def disconnect():
    disconnect_cpp()
    sima_log_info("MLA runtime disconnected")
