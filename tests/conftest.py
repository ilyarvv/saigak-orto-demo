"""Choose Qt's test backend before any test creates the process-wide application."""

import os


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
