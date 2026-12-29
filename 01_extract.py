"""Phase 1: read the CDC SAS transport file and keep only the columns we need."""
import pandas as pd, time
COLS = ["DIABETE4","_BMI5CAT","BPHIGH6","TOLDHI3","_MICHD","CVDSTRK3","CHCKDNY2",
        "_TOTINDA","_FRTLT1A","_VEGLT1A","_SMOKER3","_RFDRHV9",
        "GENHLTH","PHYSHLTH","MENTHLTH","DIFFWALK",
        "_AGEG5YR","_SEX","_RACEGR3","_INCOMG1","_EDUCAG","_URBSTAT",
        "_HLTHPL2","PERSDOC3","MEDCOST1","CHECKUP1","_LLCPWT","_STATE"]
t=time.time(); parts=[]
for chunk in pd.read_sas("raw/LLCP2025.XPT", format="xport", chunksize=50000):
    miss=[c for c in COLS if c not in chunk.columns]
    if miss: print("MISSING:",miss); COLS=[c for c in COLS if c in chunk.columns]
    parts.append(chunk[COLS])
df=pd.concat(parts, ignore_index=True)
df.to_parquet("brfss2025_subset.parquet")
print(df.shape, round(time.time()-t),"s")
