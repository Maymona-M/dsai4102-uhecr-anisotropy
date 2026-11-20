"""Generate and save all simulated skies. Run: python generate_skies.py events_clean.csv
Needs sky_sim.py in the same folder. Same seeds -> same skies for the whole team."""
import sys
import pandas as pd
from sky_sim import make_null_skies, make_planted_skies, save_skies

csv = sys.argv[1] if len(sys.argv) > 1 else "events_clean.csv"
df = pd.read_csv(csv)                       # all 2,635 events (>= 32 EeV)

# 1) Null skies: observed dec (KDE) + random RA. No clusters.
null = make_null_skies(df, n_sims=1000, seed=42)
save_skies("null_skies_1000.npz", skies=null)

# 2) Planted skies: null background + ONE known cluster each.
#    Grid: 4 sizes x 4 spreads, cycled so each combo appears ~equally often.
planted = make_planted_skies(df, n_sims=500, seed=1,
                             n_clusters=(5, 8, 12, 20),
                             sigmas_deg=(5, 10, 20, 30))
save_skies("planted_skies_500.npz", **planted)

print("null:", null.shape, "| planted:", planted["skies"].shape)
