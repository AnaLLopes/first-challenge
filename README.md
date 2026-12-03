# Data centers e água

Quanto um data center pesa na água de uma cidade, e o que uma cidade precisa saber antes de recebê-lo.

Challenge 1 · Residência em IA · Instituto Eldorado
Squad: Alan, Ana, Antonio, Charles, Gabriel e Marla · Entrega: 18/12/2026

> Status: resultados exploratórios. Itens com **[a confirmar]** dependem de validação da equipe ou dos mentores.

## Contexto e pergunta

Data centers de IA consomem água, principalmente no resfriamento, e as cidades costumam aprová-los sem saber quanto. Eldorado do Sul (RS) deve receber um projeto da Scala (Scala AI City), e não há medição pública de água para esse caso.

**Pergunta essencial:** como a instalação de data centers afeta o uso de água de uma cidade, e como estimar esse impacto antes de um novo data center ser construído?

**Objetivo:** modelo de ML próprio (sem LLM) que aprenda como o consumo de água de data centers varia ao longo do ano com o clima, e aplicação em cenários para Eldorado do Sul, com faixas de incerteza.

## Alvo do modelo: fator sazonal

O volume absoluto de água depende da tendência de crescimento (ampliações, novos prédios), não do clima. Por isso o alvo do modelo é o **fator sazonal**:

`fator sazonal = água do mês ÷ média móvel centrada de 12 meses`

Um fator de 1 é a média do ano; perto de 0, quase sem água. O WUE (litros por kWh de energia de TI) fica como referência por tecnologia de resfriamento, não como alvo do modelo.

## Dados

| Base | Conteúdo | Período |
|---|---|---|
| The Dalles (OR, EUA) | Água mensal por campus do Google (hidrômetros da prefeitura), clima do aeroporto (NOAA GSOM) e umidade (IEM) | 2017–2026 |
| Loudoun (VA, EUA) | Água potável faturada a data centers, agregada | 2019–2023 |
| Prince William e outros (VA) | 68 instalações com registro mensal (Data Center Water Leaks) | 2023–2026 |
| Painel Meta e Microsoft | Retirada de água e eletricidade anual de 46 locais, com clima de reanálise ERA5 | 2020–2025 |
| Eldorado do Sul | Clima horário da estação INMET A801 (Porto Alegre) | 2017–2026 |
| Disponibilidade | Vazão do Potomac (USGS 01646500) e seca por condado (U.S. Drought Monitor) | 2018–2026 |

Os dados consolidados e o dicionário de todas as colunas estão em `data/processed/`. As fontes são públicas. A fonte do Data Center Water Leaks declara FOIA e relatórios corporativos, sem documentos primários verificados, e a série de Loudoun vem de uma apresentação de uma coalizão de moradores **[confirmar com as concessionárias]**.

## Modelo e avaliação

- **Linha de base:** fator médio de cada mês do ano (com deslocamento de 6 meses para o hemisfério sul).
- **Modelo principal:** regressão linear do logaritmo do fator sobre a temperatura máxima média do mês e seu quadrado.
- **Instalações de regime híbrido:** curva em degrau, com um limiar de temperatura a partir do qual a água sobe.
- **Comparação:** Random Forest **[pendente]**.
- **Validação:** treino no passado e teste no futuro; treino em um campus e teste em outro; deixando um ano de fora.

## Resultados exploratórios

Erro médio do fator sazonal, em pontos percentuais:

| Cenário | Sem clima | Mês do ano | Tmax | Tmax + Tmax² |
|---|---|---|---|---|
| Taylor Lake: treino até 2023, teste 2024–jan/2026 | 21,8 | 3,2 | 4,6 | 2,5 |
| Columbia Rd: treino até 2021, teste 2022–2023 | 23,0 | 5,0 | 7,5 | 7,3 |
| Taylor Lake → Columbia Rd | 26,3 | 6,2 | 8,7 | 7,0 |
| Columbia Rd → Taylor Lake | 22,2 | 6,4 | 7,1 | 7,5 |

- **Volume absoluto:** o clima não melhora a previsão para frente. O erro fica entre 11% e 27%, e a linha de base simples empata ou ganha.
- **Loudoun (clima úmido):** com a temperatura do mês anterior, R² de 0,93 (erro médio de 8,1 pontos). Um modelo treinado só em The Dalles acompanha a forma (correlação de 0,97), mas subestima a amplitude: 2,7% por °C em The Dalles contra 5,5% em Loudoun.
- **Instalações da Virgínia:** 23 de 68 mostram regime "sazonal forte". A água só aparece acima de cerca de 25 °C de temperatura máxima média do mês (mediana por instalação 25,0 °C), com R² de 0,87 no conjunto.
- **Umidade:** em todas as séries mensais o bulbo úmido acompanha a temperatura (correlação de 0,99 ou mais), então não dá para isolar o efeito da umidade.
- **Água por kWh entre locais:** o painel de 32 locais confiáveis não mostra relação clara com o clima. A tecnologia de resfriamento pesa mais.
- **Pressão sobre o rio:** a água dos data centers de Loudoun chega a 0,49% da vazão média do Potomac e a 1,38% da menor vazão diária. O gargalo provável é a capacidade local de tratamento e distribuição, não o rio.

## Cenários para Eldorado do Sul

Os cenários **não são previsões validadas**: o modelo foi treinado em climas e tecnologias de outros lugares, e o regime de resfriamento de Eldorado ainda não é público.

| Cenário | Resfriamento | Referência |
|---|---|---|
| Fechado | Circuito fechado ou ar | Próximo de zero; a Scala divulga WUE zero **[promessa, a verificar]** |
| Híbrido | Água só nos dias quentes | Curva em degrau; limiar de cerca de 25 °C, com a amplitude em faixa |
| Aberto | Evaporativo | Cerca de 1 L/kWh (The Dalles, River Rd) |

O clima de Eldorado vem de Porto Alegre (A801). Seu bulbo úmido p95 é de cerca de 23,5 °C, contra 19,6 °C em The Dalles; Loudoun chega a cerca de 24 °C. A amplitude sazonal é apresentada como faixa, com a inclinação de The Dalles como limite inferior e a de Loudoun como superior.

## Limitações

- Água faturada não é consumo; as datas podem ser de faturamento; falta capacidade em MW, tipo de resfriamento e separação da irrigação.
- The Dalles é um clima seco com uma tecnologia; Eldorado fica fora do domínio de treino em umidade.
- O WUE aproximado de The Dalles depende de MW estimado por satélite, com carga total presumida.
- A vazão do rio não é a água disponível para captação, e a capacidade das concessionárias não foi encontrada.

## Estrutura e como rodar

```text
README.md
docs/TOKENWISE.md       # exploração anterior (recomendador de modelos)
scripts/                # coleta e consolidação
data/processed/         # planilhas consolidadas e dicionários
reports/                # figuras
```

Ambiente (macOS ou Linux):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install requests pandas numpy openpyxl matplotlib
python scripts/baixar_iem.py            # clima de The Dalles (IEM)
python scripts/baixar_iem_ashburn.py    # clima de Loudoun (IAD)
python scripts/baixar_iem_virginia.py   # clima de Manassas (HEF) e Dulles
python scripts/baixar_agua_virginia.py  # vazão do Potomac e seca
python scripts/painel_clima_sites.py    # clima por local (ERA5) para o painel
```

Nenhuma chave de API é necessária. Nunca versione arquivos `.env`.

## Cronograma

| Etapa | Prazo | Situação |
|---|---|---|
| Dados e clima consolidados | até 6/12 | Feito |
| Treino final e teste do modelo | até 11/12 | [ ] |
| Cenários de Eldorado | até 13/12 | [ ] |
| Síntese e checklist | até 14/12 | [ ] |
| Entrega e ensaio | 14 a 18/12 | [ ] |

## Perguntas para os mentores

1. O fator sazonal (forma) atende como alvo do ML, com o WUE como referência por tecnologia?
2. A meta pode ser formulada como erro do fator em campus não visto, com a amplitude reportada em faixa?
3. Se Eldorado não fechar, apresentar até o Degrau 5, com cenários abertos, é aceitável?

## Referências

- [Prefeitura de The Dalles: dados do Google](https://www.thedalles.gov/business/google_data_centers/)
- [Iowa Environmental Mesonet (clima horário)](https://mesonet.agron.iastate.edu/request/download.phtml)
- [INMET BDMEP](https://bdmep.inmet.gov.br/)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [USGS 01646500, Potomac em Little Falls](https://waterdata.usgs.gov/monitoring-location/USGS-01646500/)
- [U.S. Drought Monitor](https://droughtmonitor.unl.edu/DmData/DataDownload.aspx)
- [JLARC, Data Centers in Virginia (2024)](https://jlarc.virginia.gov/pdfs/reports/Rpt598.pdf)
- [ISO/IEC 30134-9 (WUE)](https://www.iso.org/standard/77692.html)
