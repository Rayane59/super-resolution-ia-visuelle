"""Use the same Windows startup order as the Gradio server."""
from importlib.util import find_spec
import sys

if sys.platform == "win32" and find_spec("pandas") is not None:
    # PyArrow may fail to initialize after torch.set_num_threads on this platform.
    import pandas as pd

    pd.options.mode.string_storage = "python"
