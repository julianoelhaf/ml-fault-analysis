"""Automatic, verified access to PROTECT-90 inputs."""


def open_or_build(data_dir, work_dir, window_ms, *, workers=1):
    """Return a GridWaveforms WindowSet. Reopen verified inputs without accessing the ZIP."""
    import gridwaveforms
    from .windows import prepare

    paths = prepare(data_dir, work_dir, [window_ms], workers=workers)
    return gridwaveforms.open_windows(paths[window_ms])
