import altair as alt
import numpy as np
from scipy.stats import t as t_student
import io
import argparse
import os
import pandas as pd
from statsmodels.stats.weightstats import DescrStatsW, CompareMeans
from statsmodels.stats.diagnostic import kstest_normal
import statsmodels.formula.api as smf
from scipy.stats import kruskal
import scikit_posthocs as sp
from sklearn.linear_model import LinearRegression

parser = argparse.ArgumentParser()

parser.add_argument("-v", "--verboso", help="Mostra passo-a-passo os estágios do código", action="store_true")
parser.add_argument("--dir-entrada", help="Diretório onde estão os arquivos de entrada", default="input")
parser.add_argument("--dir-saida", help="Diretório onde serão escritos os arquivos de saída", default="output")

args = parser.parse_args()

verboso = args.verboso
dir_entrada = args.dir_entrada
dir_saida = args.dir_saida

try:
    notas_2019 = pd.read_csv(os.path.join(dir_entrada, "notas_2019.csv"), sep=";")
    notas_2020 = pd.read_csv(os.path.join(dir_entrada, "notas_2020.csv"), sep=";")
    notas_2021 = pd.read_csv(os.path.join(dir_entrada, "notas_2021.csv"), sep=";")
    notas_2022 = pd.read_csv(os.path.join(dir_entrada, "notas_2022.csv"), sep=";")
    notas_2023 = pd.read_csv(os.path.join(dir_entrada, "notas_2023.csv"), sep=";")
except:
    raise ValueError("Algum dos arquivos de entrada está faltando. Verifique se tem csv para todos os anos de 2019 a 2023")

if verboso:
    print("Descritores das tabelas de notas\n")
    print("2019:")
    print(notas_2019.describe())
    print("2020:")
    print(notas_2020.describe())
    print("2021:")
    print(notas_2021.describe())
    print("2022:")
    print(notas_2022.describe())
    print("2023:")
    print(notas_2023.describe())

avaliacoes = notas_2019.columns.tolist()
p_lim = .05

if verboso:
    print(f"\nResultado do teste de Kruskal-Wallis para os dados (p_lim={100*p_lim}%):")

resultado = {}
data = {}
for avaliacao in avaliacoes:
  grupo_2019 = notas_2019[avaliacao].dropna().tolist()
  grupo_2020 = notas_2020[avaliacao].dropna().tolist()
  grupo_2021 = notas_2021[avaliacao].dropna().tolist()
  grupo_2022 = notas_2022[avaliacao].dropna().tolist()
  grupo_2023 = notas_2023[avaliacao].dropna().tolist()
  stat, p = kruskal(grupo_2019, grupo_2020, grupo_2021, grupo_2022, grupo_2023)
  data[avaliacao] = pd.DataFrame({
      'nota': grupo_2019 + grupo_2020 + grupo_2021 + grupo_2022 + grupo_2023,
      'grupo': (['2019']*len(grupo_2019) +
                ['2020']*len(grupo_2020) +
                ['2021']*len(grupo_2021) +
                ['2022']*len(grupo_2022) +
                ['2023']*len(grupo_2023))
    })
  if np.isnan(p):
    stat, p = kruskal(grupo_2020, grupo_2021, grupo_2022, grupo_2023)
    data[avaliacao] = pd.DataFrame({
        'nota': grupo_2020 + grupo_2021 + grupo_2022 + grupo_2023,
        'grupo': (['2020']*len(grupo_2020) +
                  ['2021']*len(grupo_2021) +
                  ['2022']*len(grupo_2022) +
                  ['2023']*len(grupo_2023))
      })
  if np.isnan(p):
    stat, p = kruskal(grupo_2021, grupo_2022, grupo_2023)
    data[avaliacao] = pd.DataFrame({
        'nota': grupo_2021 + grupo_2022 + grupo_2023,
        'grupo': (['2021']*len(grupo_2021) +
                  ['2022']*len(grupo_2022) +
                  ['2023']*len(grupo_2023))
      })
  resultado[avaliacao] = p
  if verboso:
      print(f"\t{avaliacao}:\t {100*p:.8f}%")

if verboso:
    print(f"\nResultado da pos-avaliacao com Dunn (p_lim = {100*p_lim}%)")

pvalues = {}
for avaliacao in avaliacoes:
  if resultado[avaliacao] < p_lim:
    dunn = sp.posthoc_dunn(data[avaliacao], val_col='nota', group_col='grupo', p_adjust='holm')
    pvalues[avaliacao] = dunn
    if verboso:
        print(f"{avaliacao}:\n{dunn}")

if verboso:
    print("Gerando mapas de calor do resultados do teste")
chart_lookup = {}
for avaliacao, dunn_df in pvalues.items():
    # Reset index and melt the DataFrame for Altair compatibility
    # The index and columns of dunn_df are the group (year) names
    dunn_df_reset = dunn_df.reset_index().rename(columns={'index': 'Group1'})
    melted_dunn = dunn_df_reset.melt(id_vars='Group1', var_name='Group2', value_name='P-value')

    # Create the base chart
    base = alt.Chart(melted_dunn).encode(
        x=alt.X('Group2:N', title='', axis=alt.Axis(labelAngle=0)),
        y=alt.Y('Group1:N', title='')
    ).properties(
        title=avaliacao.replace('_', ' ').capitalize()
    )

    # Add rectangles for the heatmap color
    heatmap = base.mark_rect().encode(
        color=alt.Color('P-value:Q',
                        scale=alt.Scale(scheme='tealblues', reverse=True, domain=[0, 1]), # Lower P-value = darker color
                        legend=alt.Legend(title='P-value')),
        tooltip=[alt.Tooltip('Group1', title="Ano 1"), alt.Tooltip('Group2', title="Ano 2"), alt.Tooltip('P-value:Q', format='.4f')]
    )

    # Add text labels for the p-values
    text = base.mark_text(size=15).encode(
        text=alt.Text('P-value:Q', format='.4f'),
        color=alt.value('black') # Set text color to black for readability
    )

    current_chart = heatmap + text
    current_chart = current_chart.properties(width=500, height=500) # Standard size for other charts

    chart_lookup[avaliacao] = current_chart

# Prepare charts for layout
ordered_charts = []
for eval_name in avaliacoes: # Use the original order of 'avaliacoes'
    if eval_name != 'final':
        chart = chart_lookup.get(eval_name)
        if chart: # Only add if the chart exists (i.e., Kruskal test was performed)
            ordered_charts.append(chart)
ordered_charts.append(chart_lookup.get("final"))

# Create rows for the grid layout
rows = []
num_non_final = len(ordered_charts)

# Group non-final charts into pairs for rows
for i in range(0, num_non_final, 2):
    row_charts = []
    if i < num_non_final: # Add first chart in pair
        row_charts.append(ordered_charts[i])
    if i + 1 < num_non_final: # Add second chart in pair
        row_charts.append(ordered_charts[i+1])

    if row_charts: # Only add a row if it contains charts
        rows.append(alt.hconcat(*row_charts))

# Handle the last row, specifically placing 'final' chart at the bottom right
last_row_charts = []
if num_non_final % 2 != 0: # If there's an odd number of non-final charts, the last one goes to the left of 'final'
    last_row_charts.append(ordered_charts[-1])

if last_row_charts: # Only add this row if it contains charts
    rows.append(alt.hconcat(*last_row_charts))

# Concatenate all constructed rows vertically
if rows:
    final_layout = alt.vconcat(*rows)
    final_layout
else:
    print("Sem dados para visualizar")
final_layout.save(os.path.join(dir_saida, "mapa_calor.png"), ppi=200)

if verboso:
    print("Iniciando cálculo da importância de cada método")

notas_2019["aluno"]="2019-"+notas_2019.index.astype(str)
notas_2020["aluno"]="2020-"+notas_2020.index.astype(str)
notas_2021["aluno"]="2021-"+notas_2021.index.astype(str)
notas_2022["aluno"]="2022-"+notas_2022.index.astype(str)
notas_2023["aluno"]="2023-"+notas_2023.index.astype(str)

notas_2019=notas_2019.melt(["aluno"]).rename(columns={"variable":"frente", "value":"nota"})
notas_2019["ano"]="2019"

notas_2020=notas_2020.melt(["aluno"]).rename(columns={"variable":"frente", "value":"nota"})
notas_2020["ano"]="2020"

notas_2021=notas_2021.melt(["aluno"]).rename(columns={"variable":"frente", "value":"nota"})
notas_2021["ano"]="2021"

notas_2022=notas_2022.melt(["aluno"]).rename(columns={"variable":"frente", "value":"nota"})
notas_2022["ano"]="2022"

notas_2023=notas_2023.melt(["aluno"]).rename(columns={"variable":"frente", "value":"nota"})
notas_2023["ano"]="2023"

notas = pd.concat([notas_2019, notas_2020, notas_2021, notas_2022, notas_2023])

intervencoes_binario = pd.DataFrame({
    "ano": ["2019", "2020", "2021", "2022", "2023", "2019", "2020", "2021", "2022", "2023", "2019", "2020", "2021", "2022", "2023", "2019", "2020", "2021", "2022", "2023", "2019", "2020", "2021", "2022", "2023"],
    "frente": ["laboratorio", "laboratorio", "laboratorio", "laboratorio", "laboratorio", "prova", "prova", "prova", "prova", "prova", "projeto", "projeto", "projeto", "projeto", "projeto", "testinho", "testinho", "testinho", "testinho", "testinho", "teste_em_sala", "teste_em_sala", "teste_em_sala", "teste_em_sala", "teste_em_sala"],
    "RC": [0, 1, 1, 1, 1,  0, 0, 0, 0, 0,   0, 0, 0, 1, 1,   0, 0, 0, 0, 0,   0, 0, 0, 0, 0],
    "AC": [0, 0, 0, 0, 0,  0, 0, 0, 1, 1,   0, 0, 0, 0, 0,   0, 0, 1, 1, 1,   0, 0, 0, 0, 0],
    "AA": [0, 1, 1, 1, 1,  0, 0, 0, 0, 0,   0, 0, 0, 0, 0,   0, 0, 0, 0, 1,   0, 0, 0, 0, 1],
    "FT": [0, 0, 0, 0, 0,  0, 0, 0, 0, 0,   0, 0, 1, 1, 1,   0, 0, 0, 0, 0,   0, 0, 0, 0, 0],
    "anomalo": [False, False, False, True, False,   False, False, False, False, False,   False, False, True, False, False,  False, False, True, False, False,  False, False, False, False, False],
  }
)

intervencoes_cumulativo = pd.DataFrame({
    "ano": ["2019", "2020", "2021", "2022", "2023", "2019", "2020", "2021", "2022", "2023", "2019", "2020", "2021", "2022", "2023", "2019", "2020", "2021", "2022", "2023", "2019", "2020", "2021", "2022", "2023"],
    "frente": ["laboratorio", "laboratorio", "laboratorio", "laboratorio", "laboratorio", "prova", "prova", "prova", "prova", "prova", "projeto", "projeto", "projeto", "projeto", "projeto", "testinho", "testinho", "testinho", "testinho", "testinho", "teste_em_sala", "teste_em_sala", "teste_em_sala", "teste_em_sala", "teste_em_sala"],
    "RC": [0, 1, 2, 2, 2,  0, 0, 0, 0, 0,   0, 0, 0, 1, 1,   0, 0, 0, 0, 0,   0, 0, 0, 0, 0],
    "AC": [0, 0, 0, 0, 0,  0, 0, 0, 1, 1,   0, 0, 0, 0, 0,   0, 0, 1, 2, 2,   0, 0, 0, 0, 0],
    "AA": [0, 1, 2, 2, 2,  0, 0, 0, 0, 0,   0, 0, 0, 0, 0,   0, 0, 0, 0, 1,   0, 0, 0, 0, 1],
    "FT": [0, 0, 0, 0, 0,  0, 0, 0, 0, 0,   0, 0, 1, 2, 3,   0, 0, 0, 0, 0,   0, 0, 0, 0, 0],
    "anomalo": [False, False, False, True, False,   False, False, False, False, False,   False, False, True, False, False,  False, False, True, False, False,  False, False, False, False, False],
  }
)

notas_intervencoes_binario = intervencoes_binario.merge(notas, on=["ano", "frente"])
notas_intervencoes_binario = notas_intervencoes_binario[notas_intervencoes_binario["nota"].notnull()]

notas_intervencoes_cumulativo = intervencoes_cumulativo.merge(notas, on=["ano", "frente"])
notas_intervencoes_cumulativo = notas_intervencoes_cumulativo[notas_intervencoes_cumulativo["nota"].notnull()]

def executa_regressao(dados, tipo):
    dados = dados.drop("anomalo", axis=1)

    if tipo == "ols":
        dados = dados.drop("aluno", axis=1)
        modelo = smf.ols(
            "nota ~ RC + AC + AA + FT + C(frente) + C(ano)",
            data=dados,
        )
    elif tipo == "mixedlm":
        modelo = smf.mixedlm(
            "nota ~ RC + AC + AA + FT + C(frente) + C(ano)",
            data=dados,
            groups=dados["aluno"]
        )
    else:
        raise NotImplementedError("Tipo de modelo não suportado")

    resultado = modelo.fit()
    return resultado

pesos = pd.DataFrame(columns = ["RC", "AC", "AA", "FT", "modelo", "anomalo", "intervencoes"])

dados = [notas_intervencoes_binario, notas_intervencoes_cumulativo]
for dado in range(len(dados)):
    for tipo in ["ols", "mixedlm"]:
        for anomalo in [True, False]:
            notas = dados[dado]
            dados_filtrado = notas[~notas["anomalo"]] if not anomalo else notas
            resultado = executa_regressao(dados_filtrado, tipo)
            saida = resultado.summary()
            with open(os.path.join(dir_saida, f"{tipo}_{'com' if anomalo else 'sem'}_anomalos_intervencoes_{'presenca' if dado==0 else 'cumulativo'}.txt"), "w") as arquivo:
                arquivo.write(str(saida))

            if verboso:
                print(f"Resultado da análise de importância com dados anômalos:\n{saida}")

            pesos_modelo = resultado.params[resultado.params.index.isin(["RC", "AC", "AA", "FT"])].to_frame().T
            pesos_modelo["modelo"] = tipo
            pesos_modelo["anomalo"] = anomalo
            pesos_modelo["intervencoes"] = 'presenca' if dado==0 else 'cumulativo'

            pesos = pd.concat([pesos, pesos_modelo])

if verboso:
    print(f"Resumo dos pesos obtidos pelos modelos:\n{pesos}")

pesos.to_csv(os.path.join(dir_saida, "resumo_pesos.csv"), index=False)
