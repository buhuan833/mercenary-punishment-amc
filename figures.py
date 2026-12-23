import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
(root/'qa').mkdir(exist_ok=True)
for f in ['plot_fig1.py --two-regimes','plot_spatial.py','plot_fig3_layout.py','plot_fig4_layout.py','rf51/plot51.py','rf51/figures32.py','fig8/plot.py']:
 subprocess.run([sys.executable,*f.split()],cwd=root,check=True)
