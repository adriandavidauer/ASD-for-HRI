"""Download model files ahead of time: the ``asd4hri-download`` command (#141).

pip cannot run code while it installs a package, so the models are not part of the install.
Every model is downloaded automatically the first time it is used; this command fetches them
beforehand, e.g. for a robot without internet access or a Docker image::

    asd4hri-download                      # what ASD() needs by default
    asd4hri-download LipShapeCausal_ava YuNet
    asd4hri-download --all
    asd4hri-download --list

The files go to ``asd4hri.paths.models_dir()`` (``--dir`` or ``$ASD4HRI_MODELS`` to change it).
PAZ's own models (``VVAD-LRS3-LSTM``, ``CNN2Plus1D*``) go to PAZ's folder ``~/.keras/paz``.
"""

import argparse
import os
import sys

LANDMARK = {
    'LipShape': 'paz_LipShape_0.8958.keras',
    'FaceShape': 'faceFeatureModel.keras',
    'LipShapeCausal': 'LipShapeCausal.keras',
    'FaceShapeCausal': 'FaceShapeCausal.keras',
    'LipShapeCausal_ava': 'LipShapeCausal_ava.keras',
    'FaceShapeCausal_ava': 'FaceShapeCausal_ava.keras',
}
PAZ = ['VVAD-LRS3-LSTM', 'CNN2Plus1D', 'CNN2Plus1D_Filters', 'CNN2Plus1D_Layers',
       'CNN2Plus1D_Light']
DETECTORS = {
    'YuNet': 'face_detection_yunet_2026may.onnx',
    'RetinaFace': 'retinaface_resnet50.onnx',
}
DEFAULT = ['CNN2Plus1D_Light', 'YuNet']        # ASD()'s default architecture and detector


def catalog():
    """All downloadable names with a short description.

    Returns:
        dict: name -> description.
    """
    from .av import AV_MODELS, AV_PREFIX
    names = {name: 'landmark model (+ dlib landmarks)' for name in LANDMARK}
    names.update({name: 'image model (PAZ)' for name in PAZ})
    names.update({name: 'face detector' for name in DETECTORS})
    names['dlib'] = 'dlib 68-point face landmarks'
    names.update({AV_PREFIX + name: "audio-visual baseline (needs the 'av' extra to run)"
                  for name in AV_MODELS})
    return names


def fetch(name):
    """Download the files of one model if they are missing.

    Args:
        name: A key of ``catalog()``.

    Raises:
        ValueError: For an unknown name.
    """
    from .av import AV_PREFIX
    from .processors import SHAPE_PREDICTOR_68_FACE_LANDMARKS, download_model
    if name in LANDMARK:
        download_model(LANDMARK[name])
        SHAPE_PREDICTOR_68_FACE_LANDMARKS()
    elif name in DETECTORS:
        download_model(DETECTORS[name])
    elif name == 'dlib':
        SHAPE_PREDICTOR_68_FACE_LANDMARKS()
    elif name in PAZ:
        from .asd import load_vvad_classifier
        load_vvad_classifier(name)
    elif name.startswith(AV_PREFIX):
        from .av import weights_path
        weights_path(name[len(AV_PREFIX):])
    else:
        raise ValueError(f'unknown model {name!r}; see asd4hri-download --list')


def main(argv=None):
    """Command line entry point.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        int: Exit code.
    """
    p = argparse.ArgumentParser(prog='asd4hri-download', description=__doc__.split('\n')[0])
    p.add_argument('models', nargs='*', help=f'model names (default: {" ".join(DEFAULT)})')
    p.add_argument('--all', action='store_true', help='every model')
    p.add_argument('--list', action='store_true', help='list the model names and exit')
    p.add_argument('--dir', help='download folder (sets $ASD4HRI_MODELS for this run)')
    args = p.parse_args(argv)
    if args.dir:
        os.environ['ASD4HRI_MODELS'] = args.dir
    names = catalog()
    if args.list:
        width = max(map(len, names))
        for name, text in names.items():
            print(f'{name:<{width}}  {text}')
        return 0
    todo = list(names) if args.all else (args.models or DEFAULT)
    unknown = [n for n in todo if n not in names]
    if unknown:
        p.error(f'unknown model(s): {" ".join(unknown)}; see --list')
    from .paths import models_dir
    print(f'models folder: {models_dir()}')
    for name in todo:
        print(f'{name} ...', flush=True)
        fetch(name)
    return 0


if __name__ == '__main__':
    sys.exit(main())
