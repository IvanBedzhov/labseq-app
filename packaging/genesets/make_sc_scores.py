"""Build labseq/data/sc_scores.json.gz: the ready-made scores of the single-cell pages.

    uv run --with rdata python packaging/genesets/make_sc_scores.py MSIGDBR_DIR PROGENY_DIR
    uv run --with rdata python packaging/genesets/make_sc_scores.py MSIGDBR_DIR   (only the metabolic pathways, the other sets stay)

MSIGDBR_DIR: unpacked conda-forge package r-msigdbr 7.5.1 (MSigDB 7.5.1, human symbols);
PROGENY_DIR: unpacked bioconda package bioconductor-progeny 1.24.0 (Apache 2.0).
SenMayo and the Tirosh cell-cycle lists are typed in below from MSigDB (SAUL_SEN_MAYO, CC BY 4.0) and from scVelo's /
Scanpy's copy of Tirosh et al. 2016. Human -> mouse with HCOP (pairs supported by at least 3 databases).
Every set must have a published source; the ``ref`` keys are in labseq/references.py.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rdb  # noqa: E402

from labseq.analysis import orthologs as OR  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
S = """MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 CENPU HELLS RFC2 RPA2 NASP RAD51AP1
GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6 EXO1 TIPIN DSCC1 BLM CASP8AP2 USP1 CLSPN POLA1 CHAF1B
BRIP1 E2F8""".split()
G2M = """HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF TACC3 PIMREG SMC4 CCNB2 CKAP2L
CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1 KIF20B HJURP CDCA3 JPT1 CDC20 TTK CDC25C KIF2C RANGAP1 NCAPD2 DLGAP5 CDCA2 CDCA8
ECT2 KIF23 HMMR AURKA PSRC1 ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA""".split()
SENMAYO = """ACVR1B ANG ANGPT1 ANGPTL4 AREG AXL BEX3 BMP2 BMP6 C3 CCL1 CCL13 CCL16 CCL2 CCL20 CCL24 CCL26 CCL3 CCL3L1 CCL4
CCL5 CCL7 CCL8 CD55 CD9 CSF1 CSF2 CSF2RB CST4 CTNNB1 CTSB CXCL1 CXCL10 CXCL12 CXCL16 CXCL2 CXCL3 CXCL8 CXCR2 DKK1 EDN1 EGF
EGFR EREG ESM1 ETS2 FAS FGF1 FGF2 FGF7 GDF15 GEM GMFG HGF HMGB1 ICAM1 ICAM3 IGF1 IGFBP1 IGFBP2 IGFBP3 IGFBP4 IGFBP5 IGFBP6
IGFBP7 IL10 IL13 IL15 IL18 IL1A IL1B IL2 IL32 IL6 IL6ST IL7 INHA IQGAP2 ITGA2 ITPKA JUN KITLG LCP1 MIF MMP1 MMP10 MMP12
MMP13 MMP14 MMP2 MMP3 MMP9 NAP1L4 NRG1 PAPPA PECAM1 PGF PIGF PLAT PLAU PLAUR PTBP1 PTGER2 PTGES RPS6KA5 SCAMP4 SELPLG
SEMA3F SERPINB4 SERPINE1 SERPINE2 SPP1 SPX TIMP2 TNF TNFRSF10C TNFRSF11B TNFRSF1A TNFRSF1B TUBGCP2 VEGFA VEGFC VGF WNT16
WNT2""".split()
assert (len(S), len(G2M), len(SENMAYO)) == (43, 54, 125)
# former symbols, for files annotated with an older genome
ALIASES = {"CENPU": "MLF1IP", "PIMREG": "FAM64A", "JPT1": "HN1", "Cenpu": "Mlf1ip", "Pimreg": "Fam64a", "Jpt1": "Hn1"}

HALLMARK = {  # set -> (theme, name, what a high score means)
    "E2F_TARGETS": ("Cell cycle & growth", "E2F targets", "genes switched on when cells enter S phase"),
    "G2M_CHECKPOINT": ("Cell cycle & growth", "G2/M checkpoint", "genes of G2 and mitosis"),
    "MYC_TARGETS_V1": ("Cell cycle & growth", "MYC targets", "growth: ribosomes, translation, metabolism under MYC"),
    "MTORC1_SIGNALING": ("Cell cycle & growth", "mTORC1 signalling", "genes up when mTORC1 is active; low in paused cells"),
    "OXIDATIVE_PHOSPHORYLATION": ("Metabolism & stress", "Oxidative phosphorylation", "mitochondrial respiration genes"),
    "GLYCOLYSIS": ("Metabolism & stress", "Glycolysis", "sugar breakdown genes"),
    "HYPOXIA": ("Metabolism & stress", "Hypoxia (Hallmark)", "genes up in low oxygen"),
    "UNFOLDED_PROTEIN_RESPONSE": ("Metabolism & stress", "Unfolded protein response", "protein folding stress"),
    "REACTIVE_OXYGEN_SPECIES_PATHWAY": ("Metabolism & stress", "Reactive oxygen species", "genes up by oxidative stress"),
    "P53_PATHWAY": ("Metabolism & stress", "p53 pathway (Hallmark)", "p53 pathway and its target genes"),
    "APOPTOSIS": ("Metabolism & stress", "Apoptosis", "genes of cell death by caspases (activators and inhibitors)"),
    "DNA_REPAIR": ("Metabolism & stress", "DNA repair", "genes of DNA repair"),
    "INFLAMMATORY_RESPONSE": ("Inflammation", "Inflammatory response", "general inflammation"),
    "TNFA_SIGNALING_VIA_NFKB": ("Inflammation", "TNF response via NF-kB", "genes switched on by TNF through NF-kB"),
    "IL6_JAK_STAT3_SIGNALING": ("Inflammation", "IL6 / STAT3 response", "genes switched on by IL6 through STAT3"),
    "INTERFERON_ALPHA_RESPONSE": ("Inflammation", "Type I interferon response", "genes switched on by interferon alpha"),
    "INTERFERON_GAMMA_RESPONSE": ("Inflammation", "Type II interferon response", "genes switched on by interferon gamma"),
    "COMPLEMENT": ("Inflammation", "Complement", "complement system genes"),
    "EPITHELIAL_MESENCHYMAL_TRANSITION": ("Development", "Epithelial-mesenchymal transition",
                                          "mesenchymal genes, matrix and migration"),
    "NOTCH_SIGNALING": ("Development", "Notch pathway members", "genes of the Notch pathway"),
    "HEDGEHOG_SIGNALING": ("Development", "Hedgehog pathway members", "genes of the Hedgehog pathway"),
    "WNT_BETA_CATENIN_SIGNALING": ("Development", "Wnt / beta-catenin pathway members",
                                   "pathway members, inhibitors included: for activity prefer the Wnt response"),
    "ESTROGEN_RESPONSE_EARLY": ("Hormones", "Oestrogen response, early (Hallmark)", "genes up early after oestradiol"),
}
# Reactome pathways (CC0) from MSigDB, for the Metabolism tab: id -> (Reactome set, name, what the genes do)
METABOLISM = {
    "tca": ("CITRIC_ACID_CYCLE_TCA_CYCLE", "TCA cycle", "enzymes of the citric acid cycle in the mitochondria"),
    "pdh": ("REGULATION_OF_PYRUVATE_DEHYDROGENASE_PDH_COMPLEX", "Pyruvate dehydrogenase", "lets pyruvate from glycolysis into the TCA cycle, with its regulators"),
    "ppp": ("PENTOSE_PHOSPHATE_PATHWAY", "Pentose phosphate pathway", "makes NADPH and ribose from glucose"),
    "glycogen": ("GLYCOGEN_METABOLISM", "Glycogen metabolism", "stores glucose as glycogen and releases it"),
    "fao": ("MITOCHONDRIAL_FATTY_ACID_BETA_OXIDATION", "Fatty acid oxidation", "burns fatty acids in the mitochondria"),
    "fas": ("FATTY_ACYL_COA_BIOSYNTHESIS", "Fatty acid synthesis", "makes and lengthens fatty acids"),
    "triglyceride": ("TRIGLYCERIDE_METABOLISM", "Triglyceride metabolism", "stores fat and breaks it down"),
    "sphingolipid": ("SPHINGOLIPID_DE_NOVO_BIOSYNTHESIS", "Sphingolipid synthesis", "makes ceramides and sphingolipids"),
    "cholesterol": ("CHOLESTEROL_BIOSYNTHESIS", "Cholesterol synthesis", "makes cholesterol"),
    "steroid": ("METABOLISM_OF_STEROID_HORMONES", "Steroid hormone metabolism", "makes and converts steroid hormones"),
    "prostaglandin": ("SYNTHESIS_OF_PROSTAGLANDINS_PG_AND_THROMBOXANES_TX", "Prostaglandin synthesis", "makes prostaglandins and thromboxanes"),
    "ketone": ("KETONE_BODY_METABOLISM", "Ketone body metabolism", "makes and uses ketone bodies"),
    "glutamine": ("GLUTAMATE_AND_GLUTAMINE_METABOLISM", "Glutamine & glutamate", "makes and uses glutamine and glutamate"),
    "serine": ("SERINE_BIOSYNTHESIS", "Serine synthesis", "makes serine from glucose"),
    "folate": ("METABOLISM_OF_FOLATE_AND_PTERINES", "Folate (one-carbon) metabolism", "one-carbon units for nucleotides and methylation"),
    "bcaa": ("BRANCHED_CHAIN_AMINO_ACID_CATABOLISM", "Branched-chain amino acid breakdown", "breaks down leucine, isoleucine and valine"),
    "tryptophan": ("TRYPTOPHAN_CATABOLISM", "Tryptophan breakdown", "the kynurenine pathway with IDO1 and TDO2, also important for immune tolerance"),
    "purine": ("PURINE_RIBONUCLEOSIDE_MONOPHOSPHATE_BIOSYNTHESIS", "Purine synthesis", "makes purines from scratch"),
    "salvage": ("PURINE_SALVAGE", "Purine salvage", "recycles purines"),
    "glutathione": ("GLUTATHIONE_SYNTHESIS_AND_RECYCLING", "Glutathione synthesis", "makes and recycles the antioxidant glutathione"),
    "heme": ("HEME_BIOSYNTHESIS", "Heme synthesis", "makes heme"),
    "iron": ("IRON_UPTAKE_AND_TRANSPORT", "Iron uptake & transport", "iron import, storage and export; includes the proton pump of acid vesicles"),
    "retinoic": ("RA_BIOSYNTHESIS_PATHWAY", "Retinoic acid synthesis", "makes and breaks down retinoic acid"),
    "hyaluronan": ("HYALURONAN_METABOLISM", "Hyaluronan metabolism", "makes, takes up and breaks down hyaluronan"),
}
PROGENY = {"WNT": ("Signalling (response genes)", "Wnt response"), "TGFb": ("Signalling (response genes)", "TGF-beta response"),
           "MAPK": ("Signalling (response genes)", "MAPK / ERK response"),
           "PI3K": ("Signalling (response genes)", "PI3K response"),
           "JAK-STAT": ("Signalling (response genes)", "JAK-STAT response"),
           "NFkB": ("Signalling (response genes)", "NF-kB response"),
           "Hypoxia": ("Signalling (response genes)", "Hypoxia response"),
           "p53": ("Signalling (response genes)", "p53 response"),
           "VEGF": ("Signalling (response genes)", "VEGF response"),
           "Estrogen": ("Hormones", "Oestrogen response")}


def to_mouse(human: list[str]) -> list[str]:
    t = OR.convert(human, "human", "mouse", offline_ok=False)
    return [g for g in dict.fromkeys(t["ortholog"]) if g]


def main(msig: str, prog: str = "") -> None:
    out = []

    def add(id_, theme, name, what, ref, version, human, mouse=None, down_h=(), down_m=None, origin="human", context="",
            conversion="HCOP orthologs"):
        lost = 0
        if mouse is None:
            mouse, down_m = to_mouse(list(human)), to_mouse(list(down_h)) if down_h else []
            lost = len(human) + len(down_h) - len(mouse) - len(down_m)
        out.append(dict(id=id_, theme=theme, name=name, what=what, ref=ref, version=version, origin=origin, context=context,
                        conversion=conversion, lost=lost, up=dict(human=list(human), mouse=list(mouse)),
                        down=dict(human=list(down_h), mouse=list(down_m or []))))

    target = ROOT / "labseq" / "data" / "sc_scores.json.gz"
    if not prog:
        out.extend(s for s in json.loads(gzip.decompress(target.read_bytes()))["sets"] if not s["id"].startswith("m_"))
    cc = "human melanoma, single cells"
    if prog:
        add("tirosh_s", "Cell cycle & growth", "S phase", "cells copying their DNA", "tirosh", "43 genes, current symbols", S,
            context=cc)
        add("tirosh_g2m", "Cell cycle & growth", "G2/M phase", "cells about to divide or dividing", "tirosh",
            "54 genes, current symbols", G2M, context=cc)
    stem = Path(msig) / "lib/R/library/msigdbr/R/sysdata"
    sets, members, genes = (rdb.load(stem, n) for n in ("msigdbr_genesets", "msigdbr_geneset_genes", "msigdbr_genes"))
    sym = genes.drop_duplicates("gene_id").set_index("gene_id")["human_gene_symbol"]

    def get(name: str) -> tuple[list[str], str]:
        gid = sets.loc[sets["gs_name"] == name, "gs_id"].iloc[0]
        ids = members.loc[members["gs_id"] == gid, "gene_id"]
        return sorted(set(sym.reindex(ids).dropna())), str(gid)

    def metabolism() -> None:
        for k, (src, name, what) in METABOLISM.items():
            g, gid = get(f"REACTOME_{src}")
            add(f"m_{k}", "Metabolism", name, what, "reactome", f"Reactome, from MSigDB 7.5.1, {gid}", g, context="human pathway map, curated by experts; genes of the enzymes and transporters")

    def save() -> None:
        blob = json.dumps({"aliases": ALIASES, "sets": out}, indent=0).encode()
        with open(target, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as z:
            z.write(blob)
        for s in out:
            print(f"{s['id']:40} human {len(s['up']['human'])}+{len(s['down']['human'])}  mouse {len(s['up']['mouse'])}+"
                  f"{len(s['down']['mouse'])}  lost {s['lost']}")

    if not prog:
        metabolism()
        save()
        return
    for k, (theme, name, what) in HALLMARK.items():
        g, gid = get(f"HALLMARK_{k}")
        add(f"h_{k.lower()}", theme, name, what, "msigdb", f"MSigDB 7.5.1, {gid}", g,
            context="human, summary of many published sets, mostly cell lines and tumours")
    for m in PROGENY:
        theme, name = PROGENY[m]
        tabs = {}
        for sp in ("human", "mouse"):
            t = rdb.load(Path(prog) / "lib/R/library/progeny/data/Rdata", f"model_{sp}_full")
            t = t[t["pathway"].astype(str) == m].sort_values("p.value").head(100)
            tabs[sp] = ([str(x) for x in t.loc[t["weight"] > 0, "gene"]], [str(x) for x in t.loc[t["weight"] < 0, "gene"]])
        add(f"p_{m.lower().replace('-', '_')}", theme, name,
            f"genes that change when the {name.removesuffix(' response')} pathway is switched on (up genes minus down genes)",
            "progeny", "PROGENy 1.24, 100 most responsive genes", tabs["human"][0], tabs["mouse"][0], tabs["human"][1],
            tabs["mouse"][1], context="human cell lines, pathway switched on or off in experiments",
            conversion="mouse version by the authors (Holland 2020)")
    add("senmayo", "Ageing & senescence", "SenMayo (senescence)", "senescent cells and what they secrete (SASP)", "senmayo",
        "MSigDB SAUL_SEN_MAYO, 125 genes", SENMAYO, context="literature-based; tested in human and mouse bone and marrow")
    g, gid = get("FRIDMAN_SENESCENCE_UP")
    add("fridman_up", "Ageing & senescence", "Senescence, up (Fridman)", "genes up in senescent cells in culture", "fridman",
        f"MSigDB 7.5.1, {gid}", g, context="human cells in culture, several studies combined")
    g, gid = get("HSIAO_LIVER_SPECIFIC_GENES")
    add("control_liver", "Negative control", "Liver genes (should show nothing)",
        "adult liver genes: outside liver, yolk sac or gut endoderm no real change is expected", "hsiao",
        f"MSigDB 7.5.1, {gid}", g, context="human adult liver, bulk tissue")
    metabolism()
    save()


if __name__ == "__main__":
    main(*sys.argv[1:3])
