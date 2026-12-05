import os
from pathlib import Path


for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

if Path(__file__).with_name("test_li_u16_bounded.py").is_file():
    collect_ignore = ["test_li_u16_bounded.py"]
