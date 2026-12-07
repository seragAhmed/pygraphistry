from typing import Any, Union
from weakref import WeakValueDictionary
from graphistry.Plottable import Plottable
from graphistry.util import hash_memoize, cache_coercion, WeakValueWrapper, setup_logger

def check_set_memoize(
    g: Plottable, metadata, attribute: str, name: str = "", memoize: bool = True
) -> Union[bool, Any]:
    """
    Helper Memoize function that checks if metadata args have changed for object g -- which is unconstrained save
    for the fact that it must have `attribute`. If they have not changed, will return memoized version,
    if False, will continue with whatever pipeline it is in front.
    """

    logger = setup_logger(f"{__name__}.memoization")

    if not memoize:
        logger.debug("Memoization disabled")
        return False

    hashed = None
    weakref = getattr(g, attribute)
    try:
        hashed = hash_memoize(dict(data=metadata))
    except TypeError:
        logger.warning(
            f"! Failed {name} speedup attempt. Continuing without memoization speedups."
        )
    try:
        if hashed in weakref:
            logger.debug(f"{name} memoization hit: %s", hashed)
            return weakref[hashed].v
        else:
            logger.debug(
                f"{name} memoization miss for id (of %s): %s", len(weakref), hashed
            )
    except:
        logger.debug(f"Failed to hash {name} kwargs", exc_info=True)
        pass

    if memoize and (hashed is not None):
        w = cache_coercion(hashed, WeakValueWrapper(g))
        w.v = g
        weakref[hashed] = w
    return False


def forget_memoize(g: Plottable, cache: "WeakValueDictionary[str, WeakValueWrapper]") -> None:
    """
    Drop the entries of `cache` that check_set_memoize registered for g.
    Call when the computation that was going to fill g did not finish, so a later run recomputes.
    """
    for hashed, w in list(cache.items()):
        if w.v is g:
            del cache[hashed]
