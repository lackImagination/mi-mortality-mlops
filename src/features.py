import numpy as np
import pandas as pd

COLUMNS = """ID AGE SEX INF_ANAM STENOK_AN FK_STENOK IBS_POST IBS_NASL GB SIM_GIPERT DLIT_AG ZSN_A nr11 nr01 nr02 nr03 nr04 nr07 nr08
np01 np04 np05 np07 np08 np09 np10 endocr_01 endocr_02 endocr_03 zab_leg_01 zab_leg_02 zab_leg_03 zab_leg_04 zab_leg_06
S_AD_KBRIG D_AD_KBRIG S_AD_ORIT D_AD_ORIT O_L_POST K_SH_POST MP_TP_POST SVT_POST GT_POST FIB_G_POST ant_im lat_im inf_im post_im IM_PG_P
ritm_ecg_p_01 ritm_ecg_p_02 ritm_ecg_p_04 ritm_ecg_p_06 ritm_ecg_p_07 ritm_ecg_p_08
n_r_ecg_p_01 n_r_ecg_p_02 n_r_ecg_p_03 n_r_ecg_p_04 n_r_ecg_p_05 n_r_ecg_p_06 n_r_ecg_p_08 n_r_ecg_p_09 n_r_ecg_p_10
n_p_ecg_p_01 n_p_ecg_p_03 n_p_ecg_p_04 n_p_ecg_p_05 n_p_ecg_p_06 n_p_ecg_p_07 n_p_ecg_p_08 n_p_ecg_p_09 n_p_ecg_p_10 n_p_ecg_p_11 n_p_ecg_p_12
fibr_ter_01 fibr_ter_02 fibr_ter_03 fibr_ter_05 fibr_ter_06 fibr_ter_07 fibr_ter_08
GIPO_K K_BLOOD GIPER_Na Na_BLOOD ALT_BLOOD AST_BLOOD KFK_BLOOD L_BLOOD ROE TIME_B_S R_AB_1_n R_AB_2_n R_AB_3_n
NA_KB NOT_NA_KB LID_KB NITR_S NA_R_1_n NA_R_2_n NA_R_3_n NOT_NA_1_n NOT_NA_2_n NOT_NA_3_n
LID_S_n B_BLOK_S_n ANT_CA_S_n GEPAR_S_n ASP_S_n TIKL_S_n TRENT_S_n
FIBR_PREDS PREDS_TAH JELUD_TAH FIBR_JELUD A_V_BLOK OTEK_LANC RAZRIV DRESSLER ZSN REC_IM P_IM_STEN LET_IS""".split()

TARGET_COMPLICATIONS = [
    "FIBR_PREDS", "PREDS_TAH", "JELUD_TAH", "FIBR_JELUD", "A_V_BLOK",
    "OTEK_LANC", "RAZRIV", "DRESSLER", "ZSN", "REC_IM", "P_IM_STEN", "LET_IS",
]
LATER_THAN_ADMISSION = [f"{p}_{i}_n" for p in ["R_AB", "NA_R", "NOT_NA"] for i in (1, 2, 3)]
ICU_TREATMENT = [
    "NITR_S", "LID_S_n", "B_BLOK_S_n", "ANT_CA_S_n", "GEPAR_S_n", "ASP_S_n",
    "TIKL_S_n", "TRENT_S_n",
] + [f"fibr_ter_0{i}" for i in (1, 2, 3, 5, 6, 7, 8)]

FEATURES = [
    c for c in COLUMNS
    if c not in ["ID", *TARGET_COMPLICATIONS, *LATER_THAN_ADMISSION, *ICU_TREATMENT]
]
CONTINUOUS = [
    "AGE", "S_AD_KBRIG", "D_AD_KBRIG", "S_AD_ORIT", "D_AD_ORIT", "K_BLOOD",
    "Na_BLOOD", "ALT_BLOOD", "AST_BLOOD", "KFK_BLOOD", "L_BLOOD", "ROE",
]
ORDINAL = ["INF_ANAM", "STENOK_AN", "FK_STENOK", "GB", "DLIT_AG", "TIME_B_S"]
NOMINAL = ["IBS_POST", "ZSN_A", "ant_im", "lat_im", "inf_im", "post_im"]
BINARY = [c for c in FEATURES if c not in CONTINUOUS + ORDINAL + NOMINAL]
NOMINAL_ALL = NOMINAL + ["age_group", "time_group"]
BINARY_ALL = BINARY + ["bp_zero"]
MODEL_FEATURES = CONTINUOUS + ORDINAL + NOMINAL_ALL + BINARY_ALL
TEXT_FEATURES = {"age_group", "time_group"}
NUMERIC_FEATURES = [c for c in MODEL_FEATURES if c not in TEXT_FEATURES]

assert len(COLUMNS) == 124
assert len(FEATURES) == 87


def clean_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Reproduce the leakage-safe cleaning rules from homework 1."""
    clean = frame.drop_duplicates(subset=FEATURES).copy()
    log = {"duplicates_removed": len(frame) - len(clean)}

    wrong_bp = clean.S_AD_ORIT < clean.D_AD_ORIT
    clean.loc[wrong_bp, ["S_AD_ORIT", "D_AD_ORIT"]] = np.nan
    log["invalid_blood_pressure"] = int(wrong_bp.sum())

    wrong_k = clean.K_BLOOD.notna() & (clean.GIPO_K != (clean.K_BLOOD < 4).astype(float))
    clean.loc[clean.K_BLOOD.notna(), "GIPO_K"] = (clean.K_BLOOD[clean.K_BLOOD.notna()] < 4).astype(float)
    log["gipo_k_recalculated"] = int(wrong_k.sum())

    wrong_na = clean.Na_BLOOD.notna() & (clean.GIPER_Na != (clean.Na_BLOOD > 150).astype(float))
    clean.loc[clean.Na_BLOOD.notna(), "GIPER_Na"] = (clean.Na_BLOOD[clean.Na_BLOOD.notna()] > 150).astype(float)
    log["giper_na_recalculated"] = int(wrong_na.sum())

    wrong_fk = (
        ((clean.STENOK_AN == 0) & (clean.FK_STENOK > 0))
        | ((clean.STENOK_AN > 0) & (clean.FK_STENOK == 0))
    )
    clean.loc[wrong_fk, "FK_STENOK"] = np.nan
    log["invalid_fk_stenok"] = int(wrong_fk.sum())

    clean["bp_zero"] = ((clean.S_AD_ORIT == 0) | (clean.D_AD_ORIT == 0)).astype(float)
    clean["age_group"] = pd.cut(
        clean.AGE, [0, 49, 59, 69, 200], labels=["<50", "50-59", "60-69", "70+"]
    ).astype(object)
    clean["time_group"] = pd.cut(
        clean.TIME_B_S, [0, 3, 6, 9], labels=["до 6 ч", "6-24 ч", "более суток"]
    ).astype(object)
    clean[["age_group", "time_group"]] = (
        clean[["age_group", "time_group"]].astype(object)
        .where(clean[["age_group", "time_group"]].notna(), np.nan)
    )
    return clean, log


def read_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
