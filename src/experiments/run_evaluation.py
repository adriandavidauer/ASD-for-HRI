"""End-to-end ASD evaluation: run predictions over a dataset, then calculates stats."""

import logging
import os
from datetime import datetime
from pathlib import Path

from .helpers import setup_logging
from .run_full_pipeline import build_parser, load_video_list, print_run_summary, run_pipeline_phase
from .stats import TIMESTAMP_TOLERANCE_MS, run_stats

LOGGER = logging.getLogger('evaluation')

_DEFAULT_GROUNDTRUTH = {
    'unitalk': 'csv/val_orig.csv',
    'ava':     'ava/annotations/ava_val_groundtruth.csv',
    'wasd':    'wasd/csv/val_orig.csv',
    'easycom': 'easycom/csv/{split}_orig.csv',   # --split val (sessions 4, 12) or test (10, 11)
}


def parse_args():
    """Parse the command-line flags.

    Returns:
        argparse.Namespace: The parsed flags.
    """
    p = build_parser()
    p.description = 'Run ASD over every video of a dataset, then score the predictions.'
    p.add_argument('--groundtruth_csv', default=None,
                   help='Master ground-truth CSV, relative to --data_dir (default: csv/val_orig.csv '
                        'for unitalk, ava/annotations/ava_val_groundtruth.csv for ava)')
    p.add_argument('--stats_dir', default=None,
                   help='Directory for the stats CSVs, relative to --data_dir '
                        '(default: stats/<predictions_dir>)')
    p.add_argument('--iou_threshold', type=float, default=0.5,
                   help='Minimum IoU to match a prediction to a GT box (default: 0.5)')
    p.add_argument('--timestamp_tolerance_ms', type=float, default=TIMESTAMP_TOLERANCE_MS,
                   help='Max |pred.ts - gt.ts| (ms) to align a prediction to a GT frame')
    p.add_argument('--workers', type=int, default=None,
                   help='Parallel worker processes for scoring (default: all CPUs)')
    p.add_argument('--skip_stats', action='store_true',
                   help='Only write predictions; do not score them')
    args = p.parse_args()
    for flag in ('predictions_dir', 'stats_dir'):
        if getattr(args, flag) is not None:
            try:
                setattr(args, flag, relative_to_data_dir(args.data_dir, getattr(args, flag)))
            except ValueError as exc:
                p.error(f'--{flag}: {exc}')
    return args


def relative_to_data_dir(data_dir, path):
    """Make an output folder relative to ``data_dir``.

    An absolute folder would make ``stats/<predictions_dir>`` collapse onto the predictions
    folder itself, so the stats CSVs would land among the predictions.

    Args:
        data_dir: Root data directory.
        path: Folder, either relative to ``data_dir`` or absolute and inside it.

    Returns:
        pathlib.Path: ``path`` relative to ``data_dir``.

    Raises:
        ValueError: If ``path`` is absolute and outside ``data_dir``.
    """
    path = Path(path)
    if not path.is_absolute():
        return path
    try:
        return Path(os.path.abspath(path)).relative_to(os.path.abspath(data_dir))
    except ValueError:
        raise ValueError(f'{path} is not inside --data_dir {data_dir}') from None


def code_version():
    """Version and commit of the code that runs, for the results of a run.

    In a checkout the commit comes from git. In the Docker image there is no ``.git``; the image
    build stores the release tag (or branch) and the commit in ``ASD4HRI_VERSION`` and
    ``ASD4HRI_COMMIT`` (see ``docker/Dockerfile``), which then take over (#107).

    Returns:
        tuple: ``(version, commit)``. ``version`` is ``ASD4HRI_VERSION`` if set, else the package
        version with a ``+dev`` suffix; ``commit`` is the short commit hash or None.
    """
    import subprocess
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as package_version
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                text=True, cwd=Path(__file__).parent).stdout.strip() or None
    except OSError:
        commit = None
    commit = commit or (os.environ.get('ASD4HRI_COMMIT') or '')[:7] or None
    version = os.environ.get('ASD4HRI_VERSION')
    if not version:
        try:
            version = package_version('asd4hri') + '+dev'
        except PackageNotFoundError:
            version = None
    return version, commit


def run_info(args):
    """Describe the run for ``summary.json``: config, machine and code version.

    Args:
        args: Parsed flags.

    Returns:
        dict: The description.
    """
    import platform
    version, commit = code_version()
    return {'dataset': args.dataset, 'split': args.split, 'architecture': args.architecture,
            'boxes': args.boxes, 'stride': int(args.stride),
            'av_window': args.av_window, 'audio_fallback': args.audio_fallback,
            'audio': not args.no_audio,
            'causal_mode': args.causal_mode, 'window': args.window,
            'shape_passes': getattr(args, 'shape_passes', 1),
            'shape_start_box': getattr(args, 'shape_start_box', 'none'),
            'audio_gate': getattr(args, 'audio_gate', 'none'),
            'gate_mode': getattr(args, 'gate_mode', 'product'),
            'landmarks': getattr(args, 'landmarks', 'dlib'),
            'shape_normalization': getattr(args, 'shape_normalization', 'max'),
            'scene_head': getattr(args, 'scene_head', None),
            'host': platform.node(),
            'machine': platform.machine(), 'version': version, 'git_commit': commit,
            'started_at': datetime.now().isoformat(timespec='seconds')}


def main():
    """Command-line entry point.

    Raises:
        SystemExit: If a requested video is not found or processing fails.
    """
    args = parse_args()
    log_path = setup_logging('evaluation', args.verbose)

    data_dir = Path(args.data_dir)
    result_dir = data_dir / args.predictions_dir

    LOGGER.info('run start data_dir=%s log_file=%s started_at=%s',
                data_dir.resolve(), log_path,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

    video_list = load_video_list(args, data_dir)

    if args.video:
        video_list = [item for item in video_list if item[0] == args.video]
        if not video_list:
            LOGGER.error('video_id %s not found in video_list', args.video)
            raise SystemExit(1)

    groundtruth_csv = data_dir / (args.groundtruth_csv or _DEFAULT_GROUNDTRUTH[args.dataset]
                                  .format(split=args.split))
    processed, skipped, failed = run_pipeline_phase(args, video_list, result_dir,
                                                    architecture=args.architecture,
                                                    stride=args.stride,
                                                    groundtruth_csv=groundtruth_csv)
    print_run_summary(video_list, processed, skipped, failed, result_dir)

    if args.skip_stats:
        return

    stats_dir = data_dir / (args.stats_dir or Path('stats') / args.predictions_dir)
    categories_csv = None
    if args.dataset == 'wasd':
        from .wasd_dataset import WasdDataset
        os.makedirs(stats_dir, exist_ok=True)
        categories_csv = str(stats_dir / 'categories.csv')
        WasdDataset(str(data_dir / 'wasd'), split=args.split, download=False) \
            .write_categories_csv(categories_csv)
    run_stats(str(result_dir), str(groundtruth_csv), str(stats_dir),
              categories_csv=categories_csv,
              video=args.video, iou_threshold=args.iou_threshold,
              timestamp_tolerance_ms=args.timestamp_tolerance_ms,
              workers=args.workers, verbose=args.verbose,
              log_dir=str(data_dir / 'logs_stats'), run_info=run_info(args))
    LOGGER.info('Stats files in        : %s', stats_dir)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        LOGGER.info('Interrupted.')
    except Exception as exc:
        LOGGER.exception('Fatal: %s', exc)
        raise SystemExit(1)
