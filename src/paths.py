"""Validation des chemins CLI : uniquement sous le projet ou le dossier temporaire."""
import pathlib
import tempfile


def safe_path(value):
    path = pathlib.Path(value).resolve()
    allowed = [pathlib.Path.cwd().resolve(),
               pathlib.Path(tempfile.gettempdir()).resolve()]
    if not any(path == root or root in path.parents for root in allowed):
        raise ValueError(f"Chemin refusé hors du projet : {value}")
    return path
