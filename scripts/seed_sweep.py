"""Re-run detection scoring over many synthetic seeds to show how stable precision and recall are."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from mva import evaluate, synth
from mva.reconcile import reconcile

rows = []
for s in range(1, 31):
    p, d, i, t = synth.generate(seed=s)
    det = evaluate.detection_report(reconcile(p, d, i), t, n_boot=20, seed=s)
    rows.append((det["precision"][0], det["recall"][0]))
a = np.array(rows)
print(f"30 seeds, line level: precision mean {a[:,0].mean():.3f} (min {a[:,0].min():.3f}, max {a[:,0].max():.3f}); "
      f"recall mean {a[:,1].mean():.3f} (min {a[:,1].min():.3f}, max {a[:,1].max():.3f})")
