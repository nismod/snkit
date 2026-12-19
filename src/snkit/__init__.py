"""snkit - a spatial networks toolkit"""

from importlib.metadata import PackageNotFoundError, version

# Define what is accessible directly on snkit, when a client writes::
#   from snkit import Network
from snkit.network import Network
from snkit._core import get_threads as _get_threads
from snkit._core import set_threads as _set_threads

__author__ = "Tom Russell"
__copyright__ = "Tom Russell"
__license__ = "mit"


try:
    __version__ = version(__name__)
except (PackageNotFoundError, ValueError):
    __version__ = "unknown"


def set_threads(threads: int = 0) -> None:
    """Set how many threads the operations on strict networks run on.

    Operations start on every CPU the process is allowed, which respects a
    limit set by a scheduler such as Slurm or by a container, unless the
    environment variable ``SNKIT_THREADS`` gives a number. The result of an
    operation is the same at any number of threads.

    Parameters
    ----------
    threads : int, default 0
        The number of threads. Zero is every CPU the process is allowed.
    """
    if threads < 0:
        raise ValueError("the number of threads must be zero or more")
    _set_threads(threads)


def get_threads() -> int:
    """Return how many threads the operations on strict networks run on."""
    return _get_threads()


# Define what should be imported as * when a client writes::
#   from snkit import *
__all__ = ["Network", "get_threads", "set_threads"]
