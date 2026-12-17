"""Physical-capture evaluation with explicit ground-truth labels."""
import csv
from pathlib import Path


def evaluate_captures(rows, output_csv):
    """Evaluate each captured view; rows must carry strategy and labels.

    This is an observation-based evaluation, not an estimate for uncaptured views.
    """
    out = Path(output_csv); out.parent.mkdir(parents=True, exist_ok=True)
    fields = ['view','strategy','observed_label','ground_truth_label','travel_distance_m','correct','status']
    evaluated=[]
    for r in rows:
        truth, observed = r.get('ground_truth_label'), r.get('observed_label')
        correct = None if not truth or not observed else observed == truth
        status = 'UNRESOLVED' if correct is None else ('CORRECT' if correct else 'INCORRECT')
        evaluated.append({**{k:r.get(k) for k in fields[:-2]}, 'travel_distance_m':r.get('travel_distance_m'), 'correct':correct, 'status':status})
    with out.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(evaluated)
    n=len(evaluated); labelled=[r for r in evaluated if r['correct'] is not None]
    return {'capture_count':n, 'labelled_count':len(labelled),
            'correct_count':sum(r['correct'] is True for r in labelled),
            'incorrect_count':sum(r['correct'] is False for r in labelled),
            'unresolved_count':sum(r['correct'] is None for r in evaluated),
            'accuracy_on_labelled':(sum(r['correct'] is True for r in labelled)/len(labelled)) if labelled else None,
            'scope':'Only physically captured observations with supplied ground truth are evaluated.'}
