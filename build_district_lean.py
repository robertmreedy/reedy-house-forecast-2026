import re
import pandas as pd

HOUSE_RESULTS_PATH = "data/house_results_clean.csv"
COOK_PVI_PATH = "data/cook_pvi_battleground_2026.csv"
LEGISLATORS_PATH = "data/legislators-current.csv"
OUTPUT_PATH = "data/master_district_table.csv"

LEAN_YEARS = [2022, 2024]
UNCONTESTED_CAP = 0.75  # winner capped at 75%, loser floored at 25%
NON_VOTING_DELEGATE_STATES = ["DC", "AS", "GU", "MP", "PR", "VI"]


def load_house_results() -> pd.DataFrame:
    df = pd.read_csv(HOUSE_RESULTS_PATH)
    df = df[df["state"] != "DISTRICT OF COLUMBIA"].copy()
    return df


def fix_ny_fusion_labels(df: pd.DataFrame) -> pd.Series:
    """Return a corrected party Series, fixing NY fusion mislabeling.

    Only relabels CONSERVATIVE -> REPUBLICAN / COMMON SENSE* -> DEMOCRAT
    within a (year, district) group when the real major-party label is
    absent from that group. This avoids touching cases where a fusion line
    and the real major party both appear as separate genuine candidates.
    """
    party_fixed = df["party"].copy()

    ny_mask = df["state"] == "NEW YORK"
    for (year, district), grp in df[ny_mask].groupby(["year", "district"]):
        parties_in_group = set(grp["party"].dropna())
        idx = grp.index

        if "REPUBLICAN" not in parties_in_group:
            cons_idx = idx[df.loc[idx, "party"] == "CONSERVATIVE"]
            party_fixed.loc[cons_idx] = "REPUBLICAN"

        if "DEMOCRAT" not in parties_in_group:
            cs_idx = idx[df.loc[idx, "party"].isin(
                ["COMMON SENSE", "COMMON SENSE SUFFOLK"]
            )]
            party_fixed.loc[cs_idx] = "DEMOCRAT"

    return party_fixed


def normalize_party(party_series: pd.Series) -> pd.Series:
    """Bucket party labels into 'D', 'R', or NaN by substring match."""
    party_upper = party_series.fillna("")
    is_d = party_upper.str.contains("DEMOCRAT")
    is_r = party_upper.str.contains("REPUBLICAN")

    bucket = pd.Series(pd.NA, index=party_series.index, dtype="object")
    bucket[is_d] = "D"
    bucket[is_r] = "R"
    return bucket


def build_district_two_party_share(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (year, state, district) with D/R votes, raw and
    capped two-party D vote share, and an is_uncontested flag."""
    df = df.copy()
    df["party_fixed"] = df["party"]
    ny_fixed = fix_ny_fusion_labels(df)
    df["party_fixed"] = ny_fixed
    df["party_bucket"] = normalize_party(df["party_fixed"])

    major = df[df["party_bucket"].isin(["D", "R"])]

    votes = (
        major.groupby(["year", "state", "state_po", "district", "party_bucket"])[
            "candidatevotes"
        ]
        .sum()
        .unstack("party_bucket", fill_value=0)
        .reset_index()
    )

    for col in ["D", "R"]:
        if col not in votes.columns:
            votes[col] = 0

    votes["total_votes"] = votes["D"] + votes["R"]
    votes = votes[votes["total_votes"] > 0].copy()

    votes["raw_d_share"] = votes["D"] / votes["total_votes"]
    votes["is_uncontested"] = (votes["D"] == 0) | (votes["R"] == 0)

    votes["capped_d_share"] = votes["raw_d_share"].clip(
        lower=1 - UNCONTESTED_CAP, upper=UNCONTESTED_CAP
    )
    # Only apply the cap to uncontested races; contested blowouts keep their
    # real (possibly >75% or <25%) share since that's observed behavior, not
    # an artifact of nobody filing.
    votes["capped_d_share"] = votes["raw_d_share"].where(
        ~votes["is_uncontested"], votes["capped_d_share"]
    )

    return votes


def compute_lean(votes: pd.DataFrame) -> pd.DataFrame:
    """Compute district lean (D two-party share minus national average,
    2022+2024 average) using only 2022/2024 and only current boundaries."""
    votes = votes[votes["year"].isin(LEAN_YEARS)].copy()

    # National average baseline excludes uncontested districts per year.
    national_avg = (
        votes[~votes["is_uncontested"]]
        .groupby("year")["capped_d_share"]
        .mean()
        .rename("national_avg_d_share")
    )

    votes = votes.merge(national_avg, on="year", how="left")
    votes["district_lean"] = votes["capped_d_share"] - votes["national_avg_d_share"]

    lean_by_district = (
        votes.groupby(["state", "state_po", "district"])["district_lean"]
        .mean()
        .reset_index()
        .rename(columns={"district_lean": "calc_lean"})
    )

    n_years = (
        votes.groupby(["state", "state_po", "district"])["year"]
        .nunique()
        .reset_index()
        .rename(columns={"year": "n_years_available"})
    )
    lean_by_district = lean_by_district.merge(
        n_years, on=["state", "state_po", "district"]
    )

    return lean_by_district


def lean_to_pvi_label(lean: float) -> str:
    pct = round(abs(lean) * 100)
    if pct == 0:
        return "EVEN"
    party = "D" if lean >= 0 else "R"
    return f"{party}+{pct}"


def parse_cook_pvi() -> pd.DataFrame:
    pvi = pd.read_csv(COOK_PVI_PATH)

    def parse_district(text: str):
        text = text.strip()
        m = re.match(r"^(.*) at-large$", text, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper(), 0
        m = re.match(r"^(.*) (\d+)$", text)
        if m:
            return m.group(1).upper(), int(m.group(2))
        raise ValueError(f"Unrecognized district format: {text!r}")

    parsed = pvi["district"].apply(parse_district)
    pvi["state"] = parsed.apply(lambda x: x[0])
    pvi["district_num"] = parsed.apply(lambda x: x[1])

    def parse_pvi(text: str) -> float:
        text = text.strip().upper()
        if text in ("EVEN", "EVEN+0"):
            return 0.0
        m = re.match(r"^(D|R)\+(\d+)$", text)
        if not m:
            raise ValueError(f"Unrecognized PVI format: {text!r}")
        sign = 1 if m.group(1) == "D" else -1
        return sign * int(m.group(2)) / 100.0

    pvi["cook_lean"] = pvi["pvi"].apply(parse_pvi)
    return pvi


def build_state_po_map(house_df: pd.DataFrame) -> dict:
    pairs = house_df[["state", "state_po"]].drop_duplicates()
    return dict(zip(pairs["state"], pairs["state_po"]))


def load_house_incumbents() -> pd.DataFrame:
    leg = pd.read_csv(LEGISLATORS_PATH)
    house = leg[leg["type"] == "rep"].copy()
    house = house[~house["state"].isin(NON_VOTING_DELEGATE_STATES)]

    house["district"] = house["district"].astype(int)
    house = house.rename(
        columns={
            "state": "state_po",
            "full_name": "incumbent_name",
            "party": "incumbent_party",
        }
    )
    incumbents = house[["state_po", "district", "incumbent_name", "incumbent_party"]]

    dupes = incumbents.duplicated(subset=["state_po", "district"], keep=False)
    if dupes.any():
        raise ValueError(
            f"Duplicate incumbent rows for same district:\n{incumbents[dupes]}"
        )
    return incumbents


def add_incumbency(master: pd.DataFrame) -> pd.DataFrame:
    incumbents = load_house_incumbents()
    master = master.merge(incumbents, on=["state_po", "district"], how="left")
    master["seat_is_vacant"] = master["incumbent_name"].isna()

    n_vacant = master["seat_is_vacant"].sum()
    print(f"Matched incumbents for {len(master) - n_vacant} of {len(master)} districts")
    if n_vacant > 0:
        print(f"{n_vacant} currently vacant seats:")
        print(master[master["seat_is_vacant"]][["state", "district"]].to_string(index=False))

    return master


def build_master_table() -> pd.DataFrame:
    house_df = load_house_results()
    votes = build_district_two_party_share(house_df)
    calc_lean = compute_lean(votes)

    state_po_map = build_state_po_map(house_df)

    all_districts = (
        house_df[house_df["year"] == 2024][["state", "state_po", "district"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    master = all_districts.merge(
        calc_lean[["state", "district", "calc_lean", "n_years_available"]],
        on=["state", "district"],
        how="left",
    )

    cook = parse_cook_pvi()
    cook["state_po"] = cook["state"].map(state_po_map)
    cook = cook.drop(columns=["district"]).rename(columns={"district_num": "district"})

    master = master.merge(
        cook[["state_po", "district", "cook_lean", "incumbent", "cook_rating",
              "ie_rating", "sabato_rating", "wh_rating", "econ_rating",
              "votehub_rating", "st_rating"]],
        on=["state_po", "district"],
        how="left",
    )

    master["lean"] = master["cook_lean"].where(
        master["cook_lean"].notna(), master["calc_lean"]
    )
    master["lean_source"] = master["cook_lean"].notna().map(
        {True: "cook_pvi", False: "calculated_2022_2024"}
    )
    master["pvi_label"] = master["lean"].apply(
        lambda x: lean_to_pvi_label(x) if pd.notna(x) else None
    )

    missing = master[master["lean"].isna()]
    if len(missing) > 0:
        print(f"WARNING: {len(missing)} districts have no lean value:")
        print(missing[["state", "district"]].to_string(index=False))

    master = add_incumbency(master)

    master = master.sort_values(["state", "district"]).reset_index(drop=True)
    return master


if __name__ == "__main__":
    master = build_master_table()
    print(f"Built master table: {len(master)} districts")
    print(f"  Cook PVI (battleground): {(master['lean_source']=='cook_pvi').sum()}")
    print(f"  Calculated fallback (safe): {(master['lean_source']=='calculated_2022_2024').sum()}")
    print()
    print(master[["state", "district", "lean", "pvi_label", "lean_source"]].head(15))
    master.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")