import torch

import functools
import typing


ActivationType = type[torch.nn.Module] | functools.partial | typing.Callable


def resolve_activation(fn: ActivationType) -> ActivationType:

    # if fn is torch.nn.Module() object, reject it
    if isinstance(fn, torch.nn.Module):
        raise ValueError(
            "Expected activation to be type[torch.nn.Module] or "
            "functools.partial or callable object, not torch.nn.Module() "
            "class instance object"
        )

    # if fn is torch.nn.Module and not torch.nn.Module(), accept it
    if isinstance(fn, type) and issubclass(fn, torch.nn.Module):
        return fn()

    # if fn is functool.partial(), accept it
    if isinstance(fn, functools.partial):
        # if fn is functools.partial(torch.nn.Module, *args, **kwargs), accept it
        if isinstance(fn.func, type) and issubclass(fn.func, torch.nn.Module):
            return fn()

        # if fn is functools.partial(function, *args, **kwargs)), accept it
        return fn

    # if callable function or lambda x: x * torch.sigmoid(x)), accept it
    if callable(fn):
        return fn

    # for all other cases, reject it
    raise TypeError(
        "Expected activation to be type[torch.nn.Module] or "
        f"functools.partial or callable object, got {type(fn)}"
    )
