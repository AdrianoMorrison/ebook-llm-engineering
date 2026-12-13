# Capítulo 3: Do Colab ao Primeiro Pipeline — Tokens, Modelos e Inferência na Prática

> **Nota sobre o material-fonte:** os cinco notebooks anexados (day1 a day5) são, em sua maioria, roteiros que apontam para Colabs externos. Apenas o day5 contém código executável no próprio arquivo. Por isso, este capítulo combina o que está explícito nos notebooks com a explicação dos conceitos e bibliotecas que eles introduzem. Os detalhes de implementação dos Colabs externos (day2, day3 e day4) são descritos a partir do título e da proposta de cada aula, sem inventar código que não está no arquivo.

## 1. Visão Geral e Objetivo do Módulo

Engenharia de LLMs começa com uma pergunta prática: como sair de um modelo de linguagem que existe apenas como "caixa-preta" acessada por um chat e passar a usá-lo como componente de software? Este módulo cobre o primeiro degrau dessa escada, com cinco aulas que avançam de forma progressiva:

- **Day 1 — Introdução ao Google Colab:** preparar o ambiente de trabalho na nuvem, com acesso a GPUs de forma gratuita ou de baixo custo.
- **Day 2 — Pipelines do HuggingFace:** usar a API de alto nível `pipeline` para executar modelos pré-treinados com poucas linhas de código.
- **Day 3 — Tokenizers:** entender como o texto é convertido em números antes de chegar ao modelo, e por que isso afeta custo, qualidade e limites de contexto.
- **Day 4 — Models:** descer um nível e trabalhar diretamente com os modelos da biblioteca `transformers`, que são "o cérebro" do ecossistema.
- **Day 5 — Gerador de atas de reunião:** um projeto completo que combina áudio, transcrição e geração de texto, além de mostrar uma visualização de como o modelo escolhe cada token.

### Problemas reais de engenharia que este módulo aborda

1. **Reprodutibilidade e ambiente:** como garantir que o código rode da mesma forma em qualquer máquina, sem instalar nada localmente.
2. **Acesso a hardware caro:** como usar GPUs (T4 no Colab) sem contratar infraestrutura própria.
3. **Escolha de modelo e ferramenta:** quando usar uma abstração pronta e quando descer para o nível dos modelos.
4. **Custo e limite de tokens:** por que a mesma frase pode custar e ocupar espaço de forma diferente conforme o tokenizer.
5. **Integração de vários modelos em um fluxo:** um áudio vira texto, o texto vira ata, e cada etapa é um modelo diferente.

## 2. Fundamentos Teóricos e Conceitos-Chave

### 2.1 Ambiente de notebook e computação em nuvem

Um **notebook** (formato `.ipynb`) é um documento que mistura células de texto em Markdown e células de código executáveis, com as saídas gravadas junto. O **Google Colab** executa esses notebooks em máquinas do Google, com opção de GPU. Na prática, isso significa que você pode treinar ou executar um modelo de bilhões de parâmetros sem ter uma placa de vídeo potente em casa.

Dois detalhes importantes:

- **Runtime:** é a máquina virtual que executa o código. Trocar o runtime para GPU T4 muda o hardware disponível, e o estado da memória é perdido quando a sessão encerra.
- **Secrets:** chaves de API (HuggingFace, OpenAI) não devem ficar escritas no código. O Colab oferece um cofre de *secrets* para guardá-las, e o notebook acessa essas chaves sem expô-las.

### 2.2 Pipelines: a abstração de alto nível

O HuggingFace define um **pipeline** como uma função que encapsula as três etapas de uma inferência: pré-processamento (tokenização), execução do modelo e pós-processamento (transformar os números de saída em algo legível). A analogia útil é a de uma linha de montagem: você entra com texto bruto e recebe um resultado pronto, sem precisar montar cada estação.

Essa conveniência tem um custo: você abre mão de controle fino sobre cada etapa. Por isso, pipelines são ótimos para prototipar e entender uma tarefa, mas em produção é comum precisar descer para o nível dos modelos e tokenizers, que é exatamente o caminho dos Days 3 e 4.

### 2.3 Tokens e tokenização

Um modelo de linguagem não lê letras nem palavras. Ele lê **tokens**, que são pedaços de texto mapeados para números inteiros. Um token pode ser uma palavra inteira, parte de uma palavra ou um caractere isolado, dependendo do algoritmo.

Os três algoritmos mais comuns são:

- **BPE (Byte Pair Encoding):** começa com caracteres e funde iterativamente os pares mais frequentes. É usado por modelos da família GPT.
- **WordPiece:** parecido com o BPE, mas escolhe as fusões que maximizam a verossimilhança dos dados. Usado por modelos como o BERT.
- **SentencePiece:** trata o texto como uma sequência bruta, incluindo espaços, sem depender de pré-tokenização por palavras. Muito útil para idiomas sem separação clara entre palavras.

**Por que isso importa na prática:**

- **Custo:** APIs cobram por token. Um tokenizer ineficiente para português pode gerar mais tokens para o mesmo texto.
- **Limite de contexto:** a janela de contexto é medida em tokens, não em palavras.
- **Comportamento:** palavras raras ou com acentuação podem ser quebradas de formas estranhas, afetando a qualidade da resposta.

### 2.4 Modelos, pesos e a camada de saída

Um **modelo** é, em essência, uma função matemática com milhões ou bilhões de **pesos** (weights), que são números ajustados durante o treinamento. Na inferência, os pesos ficam fixos e apenas a entrada muda.

Os modelos da biblioteca `transformers` são organizados em classes específicas por tarefa. Por exemplo, um modelo que apenas gera representações do texto é diferente de um modelo que prevê o próximo token. Escolher a classe errada é um erro comum, e o Day 4 trata exatamente dessa distinção.

### 2.5 Visualizando a predição do próximo token

Um LLM gera texto de forma **autorregressiva**: calcula uma distribuição de probabilidade sobre todo o vocabulário, escolhe um token, anexa-o ao contexto e repete. O visualizador do Day 5 expõe essa distribuição, mostrando quais tokens eram candidatos e com que probabilidade. Isso é valioso porque torna visível algo que normalmente é invisível: a resposta do modelo é uma escolha entre muitas possibilidades, não uma verdade única.

### 2.6 Geração de atas: a cadeia de modelos

O projeto do Day 5 é um exemplo de **cadeia** (chain): o áudio passa por um modelo de transcrição (reconhecimento de fala), o texto transcrito passa por um modelo de linguagem que resume e estrutura a ata. Essa separação de responsabilidades é um padrão recorrente em engenharia de LLMs: cada modelo faz uma coisa bem, e o código costura o resultado.

## 3. Stack Tecnológica e Bibliotecas

| Ferramenta | Papel no módulo |
| --- | --- |
| **Google Colab** | Ambiente de execução na nuvem, com GPU T4 gratuita ou paga. Base de todos os notebooks. |
| **Google Drive** | Armazenamento dos áudios e arquivos. O Day 5 monta o Drive no Colab para acessar os arquivos enviados. |
| **HuggingFace Hub** | Repositório de modelos e datasets. Fornece os modelos baixados pelos pipelines e pelas classes de modelo. |
| **`transformers`** | Biblioteca central do módulo. Oferece `pipeline`, tokenizers (`AutoTokenizer`) e modelos (`AutoModel`, `AutoModelForCausalLM`). |
| **`torch` (PyTorch)** | Framework de tensores e de execução dos modelos. Controla se a inferência roda na CPU ou na GPU. |
| **OpenAI SDK (`openai`)** | Cliente para a API de modelos da OpenAI. No Day 5, usado com o modelo `gpt-4.1-mini`. |
| **`visualizer` (módulo local)** | Utilitário do próprio curso que encapsula `TokenPredictor`, `create_token_graph` e `visualize_predictions` para exibir as probabilidades de tokens. |
| **`matplotlib`** | Renderização do gráfico gerado pelo visualizador (chamado via `plt.show()`). |
| **Modelo de transcrição de áudio** | Responsável por converter o áudio da reunião em texto no Day 5. Os notebooks indicam que o projeto roda bem em T4. |

> **Atenção:** o notebook do Day 5 importa `visualizer` como se fosse um pacote instalado. Em um projeto real, esse módulo precisa estar no mesmo diretório ou ser instalado, caso contrário a célula falha com `ModuleNotFoundError`.

## 4. Arquitetura e Passo a Passo da Implementação

### 4.1 Fluxo geral do módulo

```
Ambiente (Colab + GPU)
   └─> Pipeline de alto nível (Day 2)
          └─> Tokenizer: texto -> tokens -> IDs (Day 3)
                 └─> Modelo: IDs -> logits -> próximo token (Day 4)
                        └─> Projeto integrado: áudio -> transcrição -> ata (Day 5)
```

Em termos de fluxo de dados, todo caso de uso segue o mesmo esquema **entrada -> processamento -> saída**:

1. **Entrada:** texto bruto ou áudio.
2. **Processamento:** tokenização, inferência no modelo e decodificação.
3. **Saída:** texto gerado, classificação ou arquivo de ata.

### 4.2 Day 1: preparar o ambiente

O notebook de introdução é mais um guia do que um código. Os passos essenciais são: criar a conta Google, abrir o Colab, e verificar se o runtime está configurado para GPU. O Colab Pro+ é opcional, porque o nível gratuito é suficiente para as aulas.

### 4.3 Day 2: a API `pipeline`

A ideia central é executar uma tarefa inteira com uma única chamada. O código típico do HuggingFace segue este padrão (exemplo ilustrativo, não extraído do Colab):

```python
from transformers import pipeline

# Cria um pipeline de análise de sentimento.
# Na primeira execução, o modelo padrão é baixado do HuggingFace Hub.
classificador = pipeline("sentiment-analysis")

# O pipeline cuida de tokenizar, rodar o modelo e devolver o rótulo legível.
resultado = classificador("Este curso está muito bem explicado!")
print(resultado)  # Ex.: [{'label': 'POSITIVE', 'score': 0.99...}]
```

O notebook exige um **token do HuggingFace** para acessar modelos restritos. Esse token é guardado como *secret* no Colab, nunca no código.

### 4.4 Day 3: tokenizers

O foco é inspecionar como cada tokenizer quebra o mesmo texto. O padrão de uso é carregar o tokenizer associado a um modelo específico e observar os tokens resultantes:

```python
from transformers import AutoTokenizer

# O tokenizer deve ser o mesmo usado no treinamento do modelo.
# Trocar de tokenizer muda os IDs e quebra o modelo.
tokenizer = AutoTokenizer.from_pretrained("gpt2")

texto = "Engenharia de LLMs é fascinante"
ids = tokenizer.encode(texto)          # texto -> lista de IDs inteiros
tokens = tokenizer.convert_ids_to_tokens(ids)  # IDs -> pedaços legíveis

print(tokens)
print(f"Quantidade de tokens: {len(ids)}")
```

A lição prática: compare a contagem de tokens de um mesmo texto em português com diferentes tokenizers. A diferença afeta diretamente o custo e o uso da janela de contexto.

### 4.5 Day 4: modelos

Aqui a abstração é removida. Em vez de pedir uma tarefa, você carrega o modelo e controla a geração. A escolha da classe é a decisão arquitetural principal:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Carrega o tokenizer e o modelo correspondentes.
# AutoModelForCausalLM: modelo que prevê o próximo token (geração de texto).
nome_modelo = "gpt2"  # Modelo pequeno, adequado para testes em qualquer GPU.
tokenizer = AutoTokenizer.from_pretrained(nome_modelo)
modelo = AutoModelForCausalLM.from_pretrained(nome_modelo)

entrada = tokenizer("O futuro da IA é", return_tensors="pt")
saida = modelo.generate(**entrada, max_new_tokens=20)  # Limita o tamanho da resposta
print(tokenizer.decode(saida[0], skip_special_tokens=True))
```

Esse código é ilustrativo e segue o padrão da biblioteca. O Colab do Day 4 aprofunda a discussão sobre qual modelo usar para cada tarefa.

### 4.6 Day 5: gerador de atas de reunião

O projeto integra as peças anteriores. Há duas partes no notebook.

**Parte 1: visualização da inferência via OpenAI.** Esta é a célula com código executável no arquivo, reproduzida aqui com comentários adicionados:

```python
from visualizer import TokenPredictor, create_token_graph, visualize_predictions

# Pergunta enviada ao modelo. A ideia é observar a geração token a token.
mensagem = "In one sentence, describe the color orange to someone who has never been able to see"
nome_modelo = "gpt-4.1-mini"  # Modelo da OpenAI usado para gerar as predições

# Calcula as probabilidades dos próximos tokens para a mensagem.
predictor = TokenPredictor(nome_modelo)
predicoes = predictor.predict_tokens(mensagem)

# Monta um grafo com os tokens candidatos e as probabilidades associadas.
G = create_token_graph(nome_modelo, predicoes)

# Renderiza o grafo com matplotlib e exibe a figura.
plt = visualize_predictions(G)
plt.show()
```

Observe a separação de responsabilidades: o `TokenPredictor` faz a inferência, o `create_token_graph` organiza os dados, e o `visualize_predictions` cuida da apresentação. Essa divisão é uma boa prática mesmo fora do contexto didático.

**Parte 2: o gerador de atas.** O fluxo esperado é o seguinte:

1. Montar o Google Drive no Colab para acessar o áudio da reunião.
2. Transcrever o áudio para texto com um modelo de reconhecimento de fala.
3. Enviar a transcrição a um modelo de linguagem com instruções para produzir uma ata estruturada (participantes, decisões, pendências).
4. Salvar a ata de volta no Drive.

## 5. Boas Práticas, Armadilhas e Otimizações

### Gestão de memória e GPU

- **Modelos grandes não cabem em qualquer T4.** A T4 tem cerca de 16 GB de VRAM. Antes de carregar um modelo, estime o tamanho dos pesos (parâmetros × bytes por parâmetro). Modelos em precisão reduzida (float16 ou quantizados) ocupam bem menos memória.
- **Libere a memória entre experimentos.** Reiniciar o runtime é a forma mais segura de limpar a VRAM quando um modelo anterior ficou carregado.
- **Verifique se a GPU está ativa.** Um erro comum é executar tudo na CPU sem perceber, o que deixa a inferência muito lenta. `torch.cuda.is_available()` confirma o acesso.

### Tokenização e custo

- **Use sempre o tokenizer do modelo.** Trocar o tokenizer altera os IDs e produz saídas sem sentido.
- **Meça antes de estimar custo.** Conte os tokens reais do seu texto em vez de supor que uma palavra equivale a um token. Para português, a proporção costuma ser diferente do inglês.

### Segurança e credenciais

- **Nunca escreva chaves no código.** Use os *secrets* do Colab para o token do HuggingFace e a chave da OpenAI. Chaves expostas em notebooks compartilhados são vazadas com frequência.
- **Cuidado com dados sensíveis em reuniões.** Atas de reunião contêm informações internas. Antes de enviar um áudio ou texto a uma API externa, verifique a política de privacidade do provedor e se o conteúdo pode ser processado por terceiros.

### Custo de API

- **Limite `max_new_tokens`.** Sem limite, a geração pode produzir respostas muito longas e caras.
- **Não repita chamadas idênticas.** Em experimentos, guarde as respostas em cache para evitar pagar duas vezes pela mesma entrada.

### Armadilhas comuns

- **Dependências do módulo `visualizer`:** o import falha se o arquivo não estiver no caminho correto.
- **Versões de bibliotecas:** mudanças na API do `transformers` podem quebrar notebooks antigos. Fixe as versões quando o projeto for crescer.
- **Expectativa de determinismo:** a geração com amostragem produz respostas diferentes a cada execução. Para testes reproduzíveis, fixe a semente (`seed`) ou desative a amostragem.

## 6. Resumo Executivo e Checklist de Revisão

**Resumo:** este módulo mostra o caminho completo de um LLM usado como ferramenta. Começa-se no ambiente gratuito do Colab, passa-se pela abstração rápida dos pipelines, desce-se para tokenizers e modelos para entender e controlar cada etapa, e termina-se em um projeto que encadeia transcrição e geração de texto. A ideia central é que um modelo de linguagem é uma sequência de transformações: texto vira tokens, tokens viram números, números viram previsões, e previsões viram texto.

**Checklist do Engenheiro:**

- [ ] Configurei o Colab com runtime de GPU e confirmei o acesso com `torch.cuda.is_available()`.
- [ ] Guardei o token do HuggingFace e as chaves de API como *secrets*, nunca no código.
- [ ] Sei explicar a diferença entre um pipeline e o uso direto de modelo e tokenizer, e quando usar cada um.
- [ ] Contei os tokens de um texto em português com um tokenizer real e avaliei o impacto no custo.
- [ ] Escolhi a classe de modelo adequada à tarefa (ex.: `AutoModelForCausalLM` para geração).
- [ ] Verifiquei as dependências do projeto de atas (`visualizer`, transcrição e acesso ao Drive) antes de rodar o fluxo completo.