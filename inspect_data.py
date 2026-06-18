import pandas as pd

df = pd.read_csv("data/1976-2024-house.tab", sep=",", quotechar='"', encoding="latin1", low_memory=False)

df = df[df["stage"] == "GEN"]
df = df[df["year"] >= 2010]

fl_uncontested = (df["state_po"] == "FL") & (df["candidatevotes"] == 1)
df.loc[fl_uncontested, "candidatevotes"] = df.loc[fl_uncontested, "totalvotes"]

group_cols = ["year", "state", "state_po", "district", "candidate"]
df_agg = df.groupby(group_cols, as_index=False).agg({
    "candidatevotes": "sum",
    "totalvotes": "max",
    "party": "first"
})

df_agg["vote_share"] = df_agg["candidatevotes"] / df_agg["totalvotes"]

df_agg["district_pad"] = df_agg["district"].astype(str).str.zfill(2)
df_agg["state_fips"] = df.groupby(group_cols)["state_fips"].first().values
df_agg["state_fips_pad"] = df_agg["state_fips"].astype(str).str.zfill(2)
df_agg["GEOID"] = df_agg["state_fips_pad"] + df_agg["district_pad"]

print(f"Shape after cleaning: {df_agg.shape}")
print(f"\nSample:")
print(df_agg.head(10))

df_agg.to_csv("data/house_results_clean.csv", index=False)
print("\nSaved to data/house_results_clean.csv")