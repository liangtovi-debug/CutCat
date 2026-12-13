"""Checkout entry for the FriBidi provisioning utility included in the wheel."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lumen.provision_caption_runtime import main

if __name__ == '__main__':
    raise SystemExit(main())
