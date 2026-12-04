"""Where asd4hri keeps its downloaded model files (#141).

In a source checkout the models live in ``src/models`` as before (Docker image, CI cache,
experiment scripts). An installed package must not write into ``site-packages``, so there they go
to the user's cache folder. Either can be overridden with an environment variable.
"""

import os
from pathlib import Path

ENV_VAR = 'ASD4HRI_MODELS'


def source_models_dir():
    """``src/models`` of a source checkout, or None for an installed package.

    A checkout is recognised by its layout: the package lies in ``src/`` next to
    ``pyproject.toml`` (also true for an editable install).

    Returns:
        pathlib.Path or None: The folder.
    """
    src = Path(__file__).resolve().parent.parent
    if src.name == 'src' and (src.parent / 'pyproject.toml').is_file():
        return src / 'models'
    return None


def models_dir(create=True):
    """Folder of the downloaded models.

    In this order: ``$ASD4HRI_MODELS``, ``src/models`` of a source checkout,
    ``$XDG_CACHE_HOME/asd4hri/models`` (default ``~/.cache/asd4hri/models``). The weights of the
    audio-visual baselines can be put elsewhere with ``$ASD4HRI_WEIGHTS`` (``asd4hri.av``).

    Args:
        create: Create the folder if it does not exist.

    Returns:
        pathlib.Path: The folder.
    """
    if os.environ.get(ENV_VAR):
        folder = Path(os.environ[ENV_VAR]).expanduser()
    else:
        folder = source_models_dir()
        if folder is None:
            cache = os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache'
            folder = Path(cache) / 'asd4hri' / 'models'
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def model_path(filename):
    """Path of one model file in ``models_dir()`` (it may not be downloaded yet).

    Args:
        filename: File name, e.g. ``'LipShapeCausal_ava.keras'``.

    Returns:
        pathlib.Path: The path.
    """
    return models_dir() / filename
