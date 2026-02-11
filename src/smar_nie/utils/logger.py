import inspect
import logging
import logging.config
import os
import time
from datetime import datetime
from functools import wraps
from logging import getLogger
from typing import Callable, Optional, List


class CustomLogger(logging.Logger):
    def _log(
        self, level, msg, args, exc_info=None, extra=None, stack_info=False
    ):
        _, _, func, _ = self.findCaller(stack_info)
        if extra is None:
            extra = {}
        extra.setdefault("prg_name", "(global scope)")
        extra.setdefault("class_name", "(global scope)")
        extra.setdefault("func_name", func)
        try:
            if "self" in inspect.stack()[2][0].f_locals.keys() or extra["prg_name"] != "(global scope)":
                class_name = (
                    inspect.stack()[2][0].f_locals["self"].__class__.__name__
                )
                if class_name:
                    extra["class_name"] = class_name

                prg_name = (
                    inspect.stack()[2][0].f_locals["self"].__class__
                    ).__module__.split(".")[-1]
                if prg_name:
                    extra["prg_name"] = prg_name
            else:
                prg_name = inspect.getsourcefile(
                    inspect.stack()[2][0]
                    ).split('/')[-1].split('.')[0]
                if prg_name:
                    extra["prg_name"] = prg_name
        except (KeyError, IndexError):
            pass
        super()._log(level, msg, args, exc_info, extra, stack_info)


def get_root_logger(log_base_dir: str, execution_id: str = None):
    logging.setLoggerClass(CustomLogger)
    logger = getLogger(__name__)
    logger.setLevel(logging.INFO)
    # Set formatter
    formatter = logging.Formatter(
        "[%(levelname)s] - %(asctime)s - "
        "%(prg_name)s.%(class_name)s.%(func_name)s - %(message)s",
        # datefmt="%m/%d/%Y %I:%M:%S",
    )
    # Set execution_id
    execution_id = datetime.now().strftime("%Y%m%d%H%M%S")
    today = execution_id[:8]
    # Create file handler
    log_dir = os.path.join(log_base_dir, today)
    os.makedirs(log_dir, exist_ok=True)
    # Create file handler
    file_handler = logging.FileHandler(f"{log_dir}/{execution_id}.log")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    # Add Handler
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def get_logger():
    logging.setLoggerClass(CustomLogger)
    logger = getLogger(__name__)
    return logger


def method_log(logger: Optional[Callable] = None):
    """
    Decorator for logging the time taken to run a function, if no logger
    is set then default to logger.info.

    Args:
        logger (logging.Logger)

    Returns:
        _decorator
    """
    def _decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            class_name = args[0].__class__.__name__
            func_name = func.__name__
            prg_name = (
                args[0].__class__
                ).__module__.split(".")[-1]
            extra = {
                "prg_name": prg_name,
                "func_name": func_name,
                "class_name": class_name
                }
            logger.info("START", extra=extra)
            start_time = time.time()
            try:
                # funcの実行
                result = func(*args, **kwargs)
            except Exception as err:
                # funcのエラーハンドリング
                logger.error(err, exc_info=True, extra=extra)
                logger.error("KILLED", extra=extra)
                raise ValueError(
                    "ERROR happened. Process is KILLED."
                )
            else:
                elapsed_time = time.time() - start_time
                minutes, seconds = divmod(elapsed_time, 60)
                logger.info(
                    f"END (elapsed time {int(minutes)} min "
                    f"{int(seconds)} seconds)",
                    extra=extra,
                )
                return result
        return wrapper
    return _decorator
