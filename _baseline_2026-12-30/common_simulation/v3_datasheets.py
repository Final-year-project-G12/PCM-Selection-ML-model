"""PREREGISTRATION_v3 section 6: datasheet register (docs/pcm_datasheet_register.csv).

The records below were typed from pages opened on 2026-12-24. "not found" means the value was not on
any page opened. Nothing is estimated.
"""
import pandas as pd

import v3_common as c
import v3_mcdm as m

DATE = "2026-12-24"
NF = "not found"
PLUSS = "https://pluss.co.in/wp-content/themes/pluss/assets/image/Literature-PLUSS/Data-Sheets/PCM/"
PT = "https://puretemp.com/home/data-sheets/"
CR = "https://redtes.udl.cat/wp-content/uploads/2026/09/poster-redtes-oriol-canaleta-croda.pdf"
PI = "https://www.pcmproducts.net/files/PlusICE%20Range%202021-1.pdf"
RT = "https://www.rubitherm.eu/media/products/datasheets/Techdata_-RT57HC_EN_21012026.PDF"
PL_SUP = "PLUSS Advanced Technologies, Gurugram (maker)"


def rec(maker, status, url, melt, freeze, latent, window, k, rho, cycles, containers, supplier, note=""):
    return dict(maker=maker, commercial_status=status, url=url, access_date=DATE if url != NF else NF,
                melting_C=melt, freezing_C=freeze, latent_heat_kJ_kg=latent, latent_window_C=window,
                conductivity_W_mK=k, density_solid_kg_m3=rho, cycles_tested=cycles,
                compatible_containers=containers, supplier_india=supplier, note=note)


REGISTER = {
    "savE® OM46": rec("PLUSS", "maker datasheet", PLUSS + "Doc%20190_PCM_OM46_TDS.pdf", "47", "45", "177 (melting)",
                      "42 to 52", "0.2 solid, 0.1 liquid", "917", "about 2000", NF, PL_SUP,
                      "compatibility data on request"),
    "savE® OM49": rec("PLUSS", "maker datasheet", PLUSS + "Doc%20269_PCM_OM49_TDS.pdf", "49", "48 and 43",
                      "224 (melting)", "44 to 53", "0.33 solid, 0.27 liquid", "816", "1200", NF, PL_SUP,
                      "two freezing values on the sheet; compatibility data on request"),
    "savE® OM55": rec("PLUSS", "maker datasheet", PLUSS + "Doc%20202_PCM_OM55_TDS.pdf", "55", "54",
                      "188 (melting)", "50 to 60", "0.16 solid, 0.10 liquid", "935", "about 2000", NF, PL_SUP,
                      "sheet says flammable, flash point 200 C; compatibility data on request"),
    "RT57HC": rec("Rubitherm", "maker datasheet", RT, "55 to 58 (peak 57)", "53 to 57 (peak 57)",
                  "240 (latent plus sensible)", "49 to 64", "0.2 both phases", "about 900", NF, NF, NF),
    "RT45HC": rec("Rubitherm", "maker datasheet", RT.replace("RT57HC", "RT45HC"), "45 to 48 (peak 47)",
                  "44 to 47 (peak 45)", "230 (latent plus sensible)", "38 to 53", "0.2 both phases", "about 900",
                  NF, NF, NF),
    "RT50": rec("Rubitherm", "maker datasheet", RT.replace("RT57HC", "RT50"), "45 to 51 (peak 49)",
                "51 to 46 (peak 50)", "160 (latent plus sensible)", "43 to 58", "0.2 both phases", "820", NF, NF, NF),
    "PureTemp 58": rec("PureTemp", "maker product page only", PT, "58", NF, "225", NF, NF, NF, NF, NF, NF,
                       "data sheet PDF not retrieved"),
    "PureTemp 60": rec("PureTemp", "maker product page only", PT, "57", NF, "200", NF, NF, NF, NF, NF, NF,
                       "maker page says 57 C and 200 J/g; the project database says 61 C and 220 kJ/kg"),
    "PureTemp 53": rec("PureTemp", "no commercial datasheet found", NF, NF, NF, NF, NF, NF, NF, NF, NF, NF,
                       "not in the maker's current data-sheet list"),
    "PlusICE A58": rec("PCM Products", "maker range brochure (2021)", PI, "58", NF, "240", NF, "0.18", "820", NF,
                       NF, NF, "database says 215 kJ/kg and 910 kg/m3"),
    "CrodaTherm 60": rec("Croda", "maker poster (datasheet needs login)", CR, "60", "60", "217", NF, NF, NF,
                         "range-wide claim of at least 10000", "range-wide claim, no materials named",
                         "not confirmed", "three-layer calorimetry; liquid density 820"),
}
# values that replace the database in the datasheet rerun (only where the maker states a number)
OVERRIDES = {
    "savE® OM46": dict(Tm_C=47, latent_heat_kJ_kg=177, TC_W_mK=0.2, density_kg_m3=917, supercooling_K=2),
    "savE® OM49": dict(Tm_C=49, latent_heat_kJ_kg=224, TC_W_mK=0.33, density_kg_m3=816, supercooling_K=1),
    "savE® OM55": dict(Tm_C=55, latent_heat_kJ_kg=188, TC_W_mK=0.16, density_kg_m3=935, supercooling_K=1),
    "RT57HC": dict(Tm_C=57, latent_heat_kJ_kg=240, TC_W_mK=0.2, density_kg_m3=900, supercooling_K=0),
    "RT45HC": dict(Tm_C=47, latent_heat_kJ_kg=230, TC_W_mK=0.2, density_kg_m3=900, supercooling_K=2),
    "RT50": dict(Tm_C=49, latent_heat_kJ_kg=160, TC_W_mK=0.2, density_kg_m3=820, supercooling_K=0),
    "PureTemp 58": dict(Tm_C=58, latent_heat_kJ_kg=225),
    "PureTemp 60": dict(Tm_C=57, latent_heat_kJ_kg=200),
    "PlusICE A58": dict(Tm_C=58, latent_heat_kJ_kg=240, TC_W_mK=0.18, density_kg_m3=820),
    "CrodaTherm 60": dict(Tm_C=60, latent_heat_kJ_kg=217),
}


def overrides_for(regime):
    """Overrides for one Regime, adding the Uttarakhand volumetric latent heat column."""
    out = {}
    for name, vals in OVERRIDES.items():
        v = dict(vals)
        if regime.uk:
            row = regime.pool[regime.pool.pcm_id == name]
            if len(row):
                rho = v.get("density_kg_m3", row.rho_H_MJ_m3.iloc[0] * 1000 / row.latent_heat_kJ_kg.iloc[0])
                v["rho_H_MJ_m3"] = rho * v["latent_heat_kJ_kg"] / 1000.0
        out[name] = v
    return out


def top3_materials():
    used = {}
    for state, cid, ranking in m.regimes():
        g = m.Regime(state, cid, ranking)
        for name in g.filed.index[g.filed.consensus_rank <= 3]:
            tag = f"{c.SHORT[state]}{cid}" + ("" if ranking == "canonical" else "(TN no-margin)")
            used.setdefault(name, []).append(tag)
    return used


def main():
    used = top3_materials()
    rerun, new_top = [], []
    for state, cid, ranking in m.regimes():
        base = m.Regime(state, cid, ranking)
        new = m.Regime(state, cid, ranking, overrides=overrides_for(base))
        old_names, old_r, _ = base.rank(base.file_weights())
        names, r, _ = new.rank(base.file_weights())
        a, b = m.tops(old_names, old_r["consensus"][0], 3), m.tops(names, r["consensus"][0], 3)
        rerun.append(dict(state=state, cluster_id=cid, ranking=ranking,
                          top1_database="; ".join(sorted(m.tops(old_names, old_r["consensus"][0], 1))),
                          top1_datasheet="; ".join(sorted(m.tops(names, r["consensus"][0], 1))),
                          top3_database="; ".join(sorted(a)), top3_datasheet="; ".join(sorted(b)),
                          top3_changed=a != b))
        new_top += [n for n in b - a if n not in used]
    pd.DataFrame(rerun).to_csv(c.OUT / "datasheet_rerun_rankings.csv", index=False)

    props = m.PROP.drop_duplicates("product").set_index("product")
    rows = []
    for name in sorted(set(used) | set(new_top)):
        r = REGISTER.get(name)
        if r is None:
            r = rec("literature", "no commercial datasheet found (literature material)", NF, NF, NF, NF, NF, NF,
                    NF, NF, NF, NF)
        db = props.loc[name] if name in props.index else None
        dbv = {} if db is None else dict(db_melting_C=db.Tm_melting, db_latent_heat_kJ_kg=db.latent_heat_melting,
                                         db_conductivity_used_W_mK=db.TC_both, db_density_solid=db.density_solid)
        rows.append(dict(material=name, top3_in="; ".join(used.get(name, ["datasheet rerun only"])), **r, **dbv))
    pd.DataFrame(rows).to_csv(c.ROOT / "docs" / "pcm_datasheet_register.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rerun).to_string(index=False))
    print(sorted(set(new_top)))


if __name__ == "__main__":
    main()
