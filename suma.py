"""
Script básico para gerar:
A) Visão geral dos dados (nº de janelas e proporção por classe)
B) Resumo de features (média ± DP) para as 4 features com maior separação entre classes

Uso:
- Ajuste DATA_PATH
- Ajuste LABEL_COL (ou já tenha "target")
- Ajuste FEATURE_COLS (ou deixe None para ele considerar todas as colunas numéricas)
"""

import numpy as np
import pandas as pd

# ----------------------------
# CONFIGURAÇÕES
# ----------------------------
DATA_PATH = "mer_features_all.csv"


# Se já existir "target" no CSV, ele usa.
# Caso contrário, cria a partir desta coluna (ex.: is_stn)
LABEL_COL = "is_stn"     # 1 = dentro STN, 0 = fora STN (ajuste se for diferente)
TARGET_COL = "target"

# Se você quiser forçar um conjunto de features específico, coloque a lista aqui.
# Se FEATURE_COLS = None, o script usa todas as colunas numéricas (exceto target).
FEATURE_COLS = ["avg_diag_line_len","shannon_entropy","sample_entropy","katz_fd","epsilon","RR","DET","L_rqa","ENT_rqa","lyapunov","hurst","dfa","higuchi","perm_entropy","lzc","apen","tsallis_ent"]
# FEATURE_COLS = None

# ----------------------------
# CARREGAR DADOS
# ----------------------------
df = pd.read_csv(DATA_PATH)

# ----------------------------
# DEFINIR TARGET BINÁRIO
# ----------------------------
if TARGET_COL not in df.columns:
    if LABEL_COL not in df.columns:
        raise ValueError(f"Não encontrei '{TARGET_COL}' nem '{LABEL_COL}' no CSV.")
    # coerção simples para 0/1
    df[TARGET_COL] = (df[LABEL_COL].astype(float) > 0).astype(int)

df[TARGET_COL] = df[TARGET_COL].astype(int)
if df[TARGET_COL].nunique() != 2:
    raise ValueError("O target precisa ser binário (0/1).")

# ----------------------------
# SELEÇÃO DE FEATURES
# ----------------------------
if FEATURE_COLS is None:
    # pega todas as numéricas, tirando o target
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    FEATURE_COLS = [c for c in numeric_cols if c != TARGET_COL]

# valida existência
missing = [c for c in FEATURE_COLS if c not in df.columns]
if missing:
    raise ValueError(f"Features ausentes no CSV: {missing}")

# ----------------------------
# "PREPROCESSAMENTO" (mínimo e transparente)
# - Não remove janelas
# - Imputa valores ausentes nas features por mediana (relata % imputado)
# ----------------------------
X = df[FEATURE_COLS].copy()
y = df[TARGET_COL].copy()

n_cells = X.size
n_missing = int(X.isna().sum().sum())
pct_missing = 100.0 * n_missing / max(1, n_cells)

# imputação por mediana (coluna a coluna)
if n_missing > 0:
    X = X.apply(lambda col: col.fillna(col.median()), axis=0)

# Mantém o dataset com o mesmo número de linhas (janelas)
df_feat = X.copy()
df_feat[TARGET_COL] = y.values

# ----------------------------
# A) VISÃO GERAL DOS DADOS
# ----------------------------
n_total = len(df_feat)
n_out = int((df_feat[TARGET_COL] == 0).sum())
n_in  = int((df_feat[TARGET_COL] == 1).sum())

pct_out = 100.0 * n_out / max(1, n_total)
pct_in  = 100.0 * n_in  / max(1, n_total)

print("\nA) Visão geral dos dados e pré-processamento")
print(f"- Total de janelas (windows): {n_total}")
print(f"- Fora do STN (classe 0): {n_out} ({pct_out:.2f}%)")
print(f"- Dentro do STN (classe 1): {n_in} ({pct_in:.2f}%)")
print(f"- Valores ausentes nas features: {n_missing}/{n_cells} ({pct_missing:.2f}%)")
if n_missing > 0:
    print("  -> Ação: imputação por mediana nas features (nenhuma janela removida).")
else:
    print("  -> Ação: nenhuma imputação necessária; nenhuma janela removida.")

# ----------------------------
# B) RESUMO DAS FEATURES (média ± DP) e separação entre classes
# - mede separação via |Cohen's d| (efeito padronizado)
# - seleciona as 4 features com maior separação
# ----------------------------
def cohen_d(x0, x1):
    x0 = np.asarray(x0, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    n0, n1 = len(x0), len(x1)
    s0 = np.nanstd(x0, ddof=1)
    s1 = np.nanstd(x1, ddof=1)
    # desvio-padrão combinado
    sp = np.sqrt(((n0 - 1) * s0**2 + (n1 - 1) * s1**2) / max(1, (n0 + n1 - 2)))
    if sp == 0 or np.isnan(sp):
        return 0.0
    return (np.nanmean(x1) - np.nanmean(x0)) / sp  # positivo => maior dentro (classe 1)

rows = []
mask0 = (df_feat[TARGET_COL] == 0)
mask1 = (df_feat[TARGET_COL] == 1)

for feat in FEATURE_COLS:
    x0 = df_feat.loc[mask0, feat]
    x1 = df_feat.loc[mask1, feat]

    m0, s0 = float(np.mean(x0)), float(np.std(x0, ddof=1))
    m1, s1 = float(np.mean(x1)), float(np.std(x1, ddof=1))

    d = float(cohen_d(x0, x1))

    rows.append({
        "feature": feat,
        "fora_mean": m0,
        "fora_sd": s0,
        "dentro_mean": m1,
        "dentro_sd": s1,
        "cohen_d": d,
        "abs_d": abs(d),
    })

summary = pd.DataFrame(rows).sort_values("abs_d", ascending=False).reset_index(drop=True)

top4 = summary.head(4).copy()

print("\nB) Resumo das 4 features com maior separação entre classes (média ± DP)")
for _, r in top4.iterrows():
    print(
        f"- {r['feature']}: "
        f"fora {r['fora_mean']:.3f} ± {r['fora_sd']:.3f} | "
        f"dentro {r['dentro_mean']:.3f} ± {r['dentro_sd']:.3f} | "
        f"Cohen's d = {r['cohen_d']:.3f}"
    )

# ----------------------------
# TABELA (DataFrame + LaTeX)
# ----------------------------
table = top4[["feature", "fora_mean", "fora_sd", "dentro_mean", "dentro_sd", "cohen_d"]].copy()

# Formata strings "média ± DP" (útil para relatório)
table["fora (média ± DP)"] = table.apply(lambda r: f"{r['fora_mean']:.3f} ± {r['fora_sd']:.3f}", axis=1)
table["dentro (média ± DP)"] = table.apply(lambda r: f"{r['dentro_mean']:.3f} ± {r['dentro_sd']:.3f}", axis=1)

table_out = table[["feature", "fora (média ± DP)", "dentro (média ± DP)", "cohen_d"]].copy()

print("\nTabela (preview):")
print(table_out.to_string(index=False))

latex = table_out.to_latex(
    index=False,
    escape=False,
    caption="Resumo (média ± DP) das quatro features com maior separação entre classes.",
    label="tab:feature_resumo",
)

with open("tabela_features_top4.tex", "w", encoding="utf-8") as f:
    f.write(latex)

print("\nArquivo LaTeX salvo em: tabela_features_top4.tex")
