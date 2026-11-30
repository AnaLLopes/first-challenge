# Data centers e água

Quanto um data center pesa na água de uma cidade, e o que uma cidade precisa saber antes de receber um.

Challenge 1 · Residência em IA · Instituto Eldorado
Squad: Alan, Ana, Antonio, Charles, Gabriel e Marla · Entrega: 18/12/2026

> Status: projeto em construção. Os itens marcados com **[a confirmar]** dependem de validação da equipe ou dos mentores.

## Contexto

Data centers de IA consomem água, principalmente no resfriamento, e as cidades costumam aprová-los sem saber quanto. Em The Dalles (Oregon, EUA), onde o Google opera três campi, a participação do Google na água da cidade cresceu de cerca de 12% (2012) para cerca de um terço (2024), segundo reportagem da OPB com registros da cidade.

Em Eldorado do Sul (RS), a Scala Data Centers prevê a Scala AI City, com capacidade planejada em fases. Não há medição pública de água nesse caso.

## Pergunta essencial e objetivo

**Pergunta essencial:** como a instalação de data centers afeta o uso de água de uma cidade, e como estimar esse impacto antes de um novo data center ser construído?

**Pergunta-guia do ML:** dado o clima do mês e a capacidade em operação, quanta água por unidade de energia o data center vai consumir?

**Objetivo:** até 18/12/2026, entregar um modelo de ML validado que estime a intensidade hídrica (WUE) de um data center a partir do clima e da tecnologia de resfriamento, e aplicá-lo em cenários para Eldorado do Sul.

Big Idea: meio ambiente e tecnologia, o custo hídrico da infraestrutura da IA.

## Restrições do desafio

- O componente que aprende é ML tradicional, sem LLM. LLMs podem ser usados como apoio ao desenvolvimento, não como modelo do projeto.
- Dados próprios ou de terceiros, com refinamento da equipe. Todas as fontes são públicas.
- Equipe de seis pessoas e prazo de entrega em 18/12/2026.

## O alvo do modelo: WUE

WUE (Water Usage Effectiveness) é a água usada pelo data center, em litros, dividida pela energia entregue aos equipamentos de TI, em kWh (ISO/IEC 30134-9). Quanto menor, mais eficiente.

Com o WUE, o consumo de água fica comparável entre locais de tamanhos diferentes e pode ser convertido em volume:

`água (m³/dia) = WUE (L/kWh) × carga de TI (MW) × 24`

Definições adotadas **[a confirmar com os mentores]**:

- Usamos o **WUE de site**, que conta só a água usada no local. A água consumida para gerar a eletricidade fica fora e é declarada como limitação.
- Nos nossos dados o WUE não é medido. Usamos um **WUE aproximado**: água medida nos hidrômetros dividida por uma energia estimada a partir de MW (Epoch AI) e de um fator de carga presumido.

### Estrutura do modelo em duas camadas

| Camada | Pergunta | Dados | Modelo |
|---|---|---|---|
| Sazonal (dentro de um local) | Quanto o WUE varia ao longo do ano com o clima? | The Dalles, mensal, 3 campi | Regressão linear com temperatura e umidade (ponto de orvalho ou bulbo úmido) |
| Nível (entre locais) | Qual o WUE médio por tecnologia de resfriamento e clima? | Cerca de 14 locais do Google, dados anuais | Regressão simples ou classes por tecnologia, validação deixando um local de fora |

O WUE de um cenário é o nível da tecnologia escolhida combinado com o fator sazonal do clima do local.

## Escada de sete perguntas

1. Quanta água um data center consome?
2. Quanto isso pesa na água da cidade?
3. O que faz o consumo variar (clima)?
4. Quanta água por unidade de energia (WUE)?
5. A cidade suporta o crescimento?
6. Quanto consumiria o data center de Eldorado do Sul?
7. O que a cidade precisa saber antes de aprovar?

Os degraus 3, 4 e 5 usam ML. Os demais combinam dados medidos, análise descritiva e cenários.

## Dados

| Fonte | Uso |
|---|---|
| Hidrômetros da prefeitura de The Dalles (2017–2026, mensal) | Alvo: água por campus |
| Captação da cidade, OWRD (1988–2025, mensal) | Peso do data center na cidade |
| Clima de The Dalles, NOAA (2017–2026, mensal) | Entradas do modelo |
| Capacidade em MW e chips, Epoch AI | Normalização por energia |
| Relatório ambiental do Google (anual, por local) | Camada entre locais |
| Plano diretor e WMCP de The Dalles | Capacidade do sistema de água |
| ALRS, FEPAM, SNIS, Corsan, INMET | Cenários de Eldorado do Sul (a buscar) |

### Refinamento feito pela equipe

- 2.189 leituras de 34 medidores agrupadas em 3 campi pelo endereço (original, Taylor Lake e campus novo).
- Cada leitura distribuída pelos dias que cobre e somada por mês do calendário.
- Validação dos totais anuais contra a imprensa (2024: 439 contra 434 milhões de galões) e dos poços do estado contra a auditoria da cidade.

### Dataset

315 linhas (105 meses × 3 campi, nov/2017 a jul/2026), 16 colunas em 5 blocos:

- Identificação: mês, ano, campus, início de operação.
- Alvo: água por dia no mês; litros por kWh (WUE aproximado).
- Entradas: mês do ano, meses desde a abertura, capacidade em MW.
- Clima: temperatura, umidade, dias quentes, chuva (e ponto de orvalho ou bulbo úmido derivado).
- Contexto: captação da cidade no mês.

## Modelo de ML e avaliação

1. **Linha de base (sem ML):** média do mesmo mês nos anos anteriores.
2. **Regressão linear:** modelo principal; cada coeficiente mostra o peso de uma variável.
3. **Random Forest:** comparação; capta efeitos não lineares, mas não extrapola além dos valores vistos no treino. Não gera os cenários de Eldorado.

Avaliação:

- Divisão no tempo: treino até 2023, teste em 2024–2025.
- Validação entre campi: deixar um campus de fora, incluindo o River Rd, que é o único de IA confirmada.
- Métricas: MAE, MAPE e ganho sobre a linha de base. O modelo só vale se superar a linha de base.
- Intervalos de incerteza, porque os meses de um mesmo campus são autocorrelacionados.
- Meta técnica: MAPE ≤ 15% em campus não visto, com MAE melhor que a linha de base.

Segundo uso do modelo (contrafactual): treinado só com o período anterior ao campus novo, ele prevê 2025 como se o campus não existisse. A diferença entre o real e o previsto estima o efeito da expansão.

## Cenários para Eldorado do Sul

Os cenários **não são previsões validadas do modelo**: o modelo foi treinado em The Dalles, e a tecnologia de resfriamento de Eldorado ainda não é pública. Os resultados saem em faixas, com premissas declaradas.

| Cenário | Resfriamento | Referência de WUE | Observação |
|---|---|---|---|
| Fechado | Circuito fechado ou ar | Próximo de zero (cerca de 0,02 L/kWh em locais resfriados a ar) | A Scala divulga WUE zero com resfriamento a ar; é uma promessa a verificar |
| Híbrido | Água só nos dias quentes | A definir com os dados dos locais do Google | Usa o clima mensal de Eldorado (INMET) |
| Aberto | Evaporativo, como The Dalles | Cerca de 1 L/kWh (0,6 a 2,1 no campus River Rd, do inverno ao verão) | Extrapolação de clima seco para clima úmido |

Cada cenário é calculado por fase de capacidade, e o consumo de pico é comparado com a folga do sistema de abastecimento. A decisão sobre os cenários finais é até 8/12.

## Indicadores

- **Impacto na cidade:** participação do data center na água captada; consumo do resto da cidade, sem o data center.
- **Eficiência hídrica:** litros por kWh, por mês e por local; diferença entre resfriamento a água e a ar.
- **Avaliação do modelo:** MAE e MAPE do WUE e do consumo; ganho sobre a linha de base; efeito estimado de +1 °C.
- **Cenários:** faixa de consumo de Eldorado por tecnologia e fase; equivalente em consumo da população local.

## Limitações

- Há um único caso medido (The Dalles). Os dados dos outros locais do Google são anuais.
- O MW é estimado por satélite, supondo carga total, e só existe para o campus novo (cerca de 18 meses). Se o MW representar a instalação inteira e não a carga de TI, o WUE aproximado tende a ser subestimado **[verificar]**.
- Os medidores podem incluir usos de água que não são de resfriamento **[verificar]**.
- A captação da cidade inclui reservatório e aquífero e não equivale a consumo; a participação do data center é um piso.
- Os resultados indicam associação, não causalidade.
- A água indireta da geração de eletricidade fica fora do escopo.
- Participação e crescimento devem indicar a base de cálculo (captação ou consumo) e o período (ano civil ou hídrico).

## Cronograma e pontos de parada

| Etapa | Prazo | Ponto de parada |
|---|---|---|
| Degraus 1 e 2: ajustes | até 2/12 | |
| Degrau 3: pipeline do modelo (clima, alvo, linha de base) | 30/11 a 6/12 | Mínimo garantido |
| Degrau 4: WUE e camada entre locais | 4 a 9/12 | |
| Degrau 5: capacidade da cidade | 6 a 11/12 | Projeto sólido |
| Degrau 6: cenários de Eldorado | 9 a 13/12 | |
| Degrau 7: síntese | 12 a 14/12 | Projeto completo |
| Entrega e ensaio | 14 a 18/12 | |

Plano B:

- Licenciamento de Eldorado indisponível: apresentar três cenários, sem escolher um.
- Plano 2025 da cidade não encontrado: usar as premissas de 2020, declaradas.
- Eldorado não fechar: apresentar até o Degrau 5, com Eldorado em cenários abertos.

## Estado atual

- [x] Fontes oficiais identificadas.
- [x] Dataset v0: 315 linhas.
- [ ] Clima preenchido nos 105 meses, com umidade ou ponto de orvalho.
- [ ] Alvo WUE aproximado definido e validado.
- [ ] Linha de base, regressão linear e Random Forest treinados.
- [ ] Camada entre locais (cerca de 14 locais do Google).
- [ ] Cenários de Eldorado do Sul.
- [ ] Síntese e checklist para licenciamento.

## Histórico: TokenWise

O repositório contém a exploração anterior do grupo, o TokenWise: um recomendador de modelo de IA mais econômico. Ele foi interrompido por prazo, sem falha conceitual identificada. Os arquivos e as instruções de coleta estão preservados em `docs/TOKENWISE.md`. **[mover o conteúdo do README anterior]**

## Perguntas em aberto para os mentores

1. O alvo WUE de site, com água indireta como limitação, atende à pergunta de viabilidade?
2. Regressão linear com linha de base e comparação com Random Forest atende ao requisito de ML?
3. Se Eldorado não fechar, apresentar até o Degrau 5 é aceitável?

## Referências

- [Prefeitura de The Dalles: Google data centers e leituras de hidrômetros](https://www.thedalles.gov/business/google_data_centers/)
- [OPB (2026): As Google's water demands grow, The Dalles aims to pull more from Mount Hood forest](https://www.opb.org/article/2026/01/15/as-googles-water-demands-grow-the-dalles-aims-to-pull-more-from-mount-hood-forest/)
- [Epoch AI: Frontier AI Data Centers](https://epoch.ai/data/ai-data-centers)
- [OWRD: Water Use Reports, City of The Dalles](https://apps.wrd.state.or.us/apps/wr/wateruse_report)
- [NOAA NCEI: clima mensal, estação USW00024219 (The Dalles)](https://www.ncei.noaa.gov)
- [Lei et al. (2025), Resources, Conservation and Recycling 219](https://doi.org/10.1016/j.resconrec.2025.108310)
- [ISO/IEC 30134-9:2022: Water usage effectiveness (WUE)](https://www.iso.org/standard/77692.html)
- [Scala Data Centers](https://scaladatacenters.com/data-centers/)
