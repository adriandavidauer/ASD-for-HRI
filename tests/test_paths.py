"""Tests for the models folder and the ``asd4hri-download`` command (#141)."""

import importlib.util
import shutil
from pathlib import Path

import pytest

from asd4hri import download, paths

SRC = Path(__file__).resolve().parent.parent / 'src'


def _installed_paths(tmp_path):
    """``asd4hri.paths`` loaded from a fake ``site-packages`` (an installed wheel's layout).

    Returns:
        module: The module.
    """
    package = tmp_path / 'site-packages' / 'asd4hri'
    package.mkdir(parents=True)
    shutil.copy(SRC / 'asd4hri' / 'paths.py', package / 'paths.py')
    spec = importlib.util.spec_from_file_location('installed_paths', package / 'paths.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_source_checkout_keeps_src_models(monkeypatch):
    """In the repository the models stay in ``src/models`` (Docker image, CI cache)."""
    monkeypatch.delenv('ASD4HRI_MODELS', raising=False)
    assert paths.source_models_dir() == SRC / 'models'
    assert paths.models_dir(create=False) == SRC / 'models'


def test_an_installed_package_uses_the_user_cache(tmp_path, monkeypatch):
    """A wheel in site-packages writes to ``$XDG_CACHE_HOME/asd4hri/models``, not next to it."""
    monkeypatch.delenv('ASD4HRI_MODELS', raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    installed = _installed_paths(tmp_path)
    assert installed.source_models_dir() is None
    folder = installed.models_dir()
    assert folder == tmp_path / 'cache' / 'asd4hri' / 'models' and folder.is_dir()
    monkeypatch.delenv('XDG_CACHE_HOME')
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    assert installed.models_dir(create=False) == tmp_path / 'home' / '.cache' / 'asd4hri' / 'models'


def test_the_environment_variable_wins(tmp_path, monkeypatch):
    """``$ASD4HRI_MODELS`` overrides both, in a checkout and installed."""
    monkeypatch.setenv('ASD4HRI_MODELS', str(tmp_path / 'm'))
    assert paths.models_dir() == tmp_path / 'm'
    assert _installed_paths(tmp_path).models_dir() == tmp_path / 'm'


def test_download_fetches_what_was_asked(tmp_path, monkeypatch, capsys):
    """Named models, the default set and --dir; nothing is downloaded for --list."""
    from asd4hri import processors
    got = []
    monkeypatch.setattr(processors, 'download_model', lambda f: got.append(f))
    monkeypatch.setattr(processors, 'SHAPE_PREDICTOR_68_FACE_LANDMARKS', lambda: got.append('dlib'))
    monkeypatch.setattr('asd4hri.asd.load_vvad_classifier', lambda name: got.append(name))
    monkeypatch.setenv('ASD4HRI_MODELS', str(tmp_path / 'before'))
    assert download.main(['LipShapeCausal_ava', 'RetinaFace', '--dir', str(tmp_path / 'm')]) == 0
    assert got == ['LipShapeCausal_ava.keras', 'dlib', 'retinaface_resnet50.onnx']
    assert str(tmp_path / 'm') in capsys.readouterr().out
    got.clear()
    download.main([])
    assert got == ['CNN2Plus1D_Light', 'face_detection_yunet_2026may.onnx']
    got.clear()
    download.main(['--list'])
    assert not got and 'AV:LR-ASD' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        download.main(['NoSuchModel'])


def test_every_listed_model_can_be_fetched(monkeypatch):
    """``fetch`` knows every name of the catalogue (with the downloads stubbed out)."""
    from asd4hri import av, processors
    monkeypatch.setattr(processors, 'download_model', lambda f: f)
    monkeypatch.setattr(processors, 'SHAPE_PREDICTOR_68_FACE_LANDMARKS', lambda: None)
    monkeypatch.setattr('asd4hri.asd.load_vvad_classifier', lambda name: None)
    monkeypatch.setattr(av, 'weights_path', lambda name: None)
    for name in download.catalog():
        download.fetch(name)
    with pytest.raises(ValueError):
        download.fetch('nope')
