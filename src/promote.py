"""Règle de promotion CT : F1 macro >= seuil ET >= version en service - 0.01.
Sortie 0 = promouvoir, 1 = refuser (la version stable reste en ligne)."""
import argparse, json, sys
from src.paths import safe_path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", default="models/metadata.json")
    p.add_argument("--current-f1", type=float, default=0.0)
    p.add_argument("--config", default="config/train.json")
    a = p.parse_args()
    meta = json.loads(safe_path(a.candidate).read_text())
    cfg = json.loads(safe_path(a.config).read_text())
    f1 = meta["metrics"]["f1_macro"]
    seuil = cfg["promotion"]["min_f1_macro"]
    ok = f1 >= seuil and f1 >= a.current_f1 - 0.01
    print(f"candidat {meta['model_version']} f1_macro={f1} seuil={seuil} "
          f"en_service={a.current_f1} -> {'PROMU' if ok else 'REFUSE'}")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
