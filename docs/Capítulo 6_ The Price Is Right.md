# Capítulo 6: "The Price Is Right" — Do Dado Bruto ao Modelo Ajustado na Estimativa de Preços de Produtos

## 1. Visão Geral e Objetivo do Módulo

Este módulo é o projeto de capstone do curso: construir um sistema capaz de **estimar quanto custa um produto a partir apenas da sua descrição textual**. A base de dados é um recorte do *Amazon Reviews 2023*, um dataset público com metadados de milhões de produtos, do qual o projeto extrai a categoria *Appliances* (eletrodomésticos) e, em seguida, outras categorias.

O problema é clássico em e-commerce, precificação dinâmica, detecção de anomalias de preço e auditoria de catálogos. Em um catálogo real, muitos produtos chegam sem preço confiável, com títulos inconsistentes, descrições poluídas por HTML e atributos faltando. O projeto mostra como transformar esse material bruto em algo utilizável e como comparar, de forma honesta, diferentes abordagens:

- **Um chute aleatório** (baseline mínimo, para calibrar a escala do erro).
- **Uma média constante** (baseline "preguiçoso", porém surpreendentemente difícil de bater).
- **Regressão linear com features manuais** (peso, comprimento do texto).
- **Regressão linear sobre representação de texto** (Bag of Words).
- **Random Forest e XGBoost** sobre o mesmo texto vetorizado.
- **Rede neural feita do zero em PyTorch.**
- **LLMs de fronteira usados sem treino** (inferência direta, *zero-shot*).
- **Fine-tuning de um modelo de fronteira** (GPT-4.1 nano) via API da OpenAI.

O fio condutor do curso é este: **antes de treinar qualquer modelo, a qualidade e a padronização dos dados determinam quase tudo**. O código dos cinco dias segue exatamente essa ordem.

---

## 2. Fundamentos Teóricos e Conceitos-Chave

### 2.1 Curadoria de dados (Data Curation)

Curadoria é o processo de selecionar, limpar, balancear e documentar o conjunto de dados antes do treino. No Dia 1, ela aparece em três frentes:

1. **Parsing e filtragem**: descartar registros sem preço ou com detalhes insuficientes. O comentário do notebook indica que só entram itens com preço entre **US$ 1 e US$ 1.000** e com informação suficiente para uma descrição útil.
2. **Análise exploratória**: histogramas de preço e de tamanho de texto, gráfico de barras por categoria, dispersão de preço contra peso e contra tamanho do texto. A pergunta por trás do gráfico é sempre a mesma: *existe um atalho simples que já resolve parte do problema?*
3. **Reamostragem ponderada**: a distribuição original é muito enviesada (muitos itens da categoria *Automotive*, quase todos baratos). O notebook corrige isso com amostragem por pesos.

Um detalhe importante da amostragem merece atenção. O código atribui peso `p²`, onde `p` é o preço normalizado entre 0 e 1. Assim, itens mais caros são sorteados com mais frequência. Além disso, a categoria *Tools_and_Home_Improvement* tem seu peso reduzido em 50% e *Automotive* em 95%. O objetivo é que o dataset final não seja dominado por produtos baratos e por uma única categoria. Esse é um ponto que todo engenheiro de dados deve dominar: **a distribuição do treino define o que o modelo aprende a considerar "normal"**.

### 2.2 Pré-processamento com LLMs (Dia 2)

Dados de catálogo costumam ser ruidosos: títulos com palavras-chave de SEO, descrições com marketing, números de peça e formatações inconsistentes. A ideia do Dia 2 é usar um LLM como **normalizador semântico**: ele recebe o texto bruto e devolve um formato padronizado, com campos fixos como *Title*, *Category*, *Brand*, *Description* e *Details*.

Isso é possível porque LLMs são bons em transformar texto livre em texto estruturado seguindo instruções. Antes, essa tarefa exigia regras manuais frágeis ou um modelo de NER treinado especificamente.

### 2.3 Baselines e métricas

Um **baseline** é uma solução simples que serve de referência. Sem ele, não sabemos se um modelo sofisticado é realmente melhor. O Dia 3 introduz uma sequência de baselines crescentes em complexidade, e o notebook mostra que a média constante já impõe um piso de erro bastante alto.

A métrica principal é o **erro absoluto médio em dólares** (reportado pela função `evaluate`). Ela tem uma vantagem sobre o MSE: a unidade é interpretável. Dizer que "o erro médio foi de US$ 56,40" comunica mais para o negócio do que "MSE = 3.180".

Para regressões, o notebook também usa **R²** (coeficiente de determinação), que indica a fração da variância explicada pelo modelo. R² próximo de zero significa que o modelo não é muito melhor do que prever a média.

### 2.4 Bag of Words e vetorização de texto

Modelos tradicionais de machine learning não leem texto; eles leem números. O **Bag of Words** (saco de palavras) transforma cada documento em um vetor onde cada posição representa uma palavra do vocabulário e o valor é a contagem de ocorrências. A ordem das palavras é perdida, mas o método é surpreendentemente eficaz para tarefas em que a presença de termos específicos (ex.: "stainless", "12V", "commercial") já é um sinal forte.

Duas variantes aparecem no projeto:

- **CountVectorizer** (Dia 3): vocabulário explícito, limitado a 2.000 palavras mais frequentes, com remoção de *stop words* em inglês.
- **HashingVectorizer** (Dia 4): aplica uma função hash em vez de construir um vocabulário. Não precisa ser ajustado (`fit`) e gera um espaço fixo de 5.000 dimensões, com `binary=True` produzindo vetores de presença/ausência.

### 2.5 Árvores, florestas e boosting

- **Árvore de decisão**: uma sequência de condições do tipo "se a palavra X aparece mais de 3 vezes, então...". Rápida, mas tende a *overfitting*.
- **Random Forest** (*bagging*): centenas de árvores treinadas em subconjuntos aleatórios de dados e de features. A predição final é a média das árvores. Reduz a variância.
- **XGBoost** (*boosting* com gradiente): as árvores são construídas em sequência, cada uma corrigindo os erros da anterior. Geralmente mais rápido e mais preciso para dados tabulares ou esparsos.

### 2.6 Redes neurais e o ciclo de treino

Uma rede neural empilha transformações lineares (`y = Wx + b`) intercaladas com funções de ativação não lineares, como a **ReLU** (`max(0, x)`). Sem a não linearidade, empilhar camadas não ganharia nada. O treino acontece em quatro etapas, que o notebook do Dia 4 destaca explicitamente:

1. **Forward pass**: calcular a predição.
2. **Cálculo da perda** (*loss*): medir o erro. Aqui, `MSELoss`.
3. **Backward pass**: propagar o erro de volta e calcular os gradientes via *autograd*.
4. **Otimização**: atualizar os **pesos** (*weights*) com um otimizador. Aqui, **Adam** com taxa de aprendizado `0.001`.

Uma analogia útil: pense na rede como um ajustador de torneiras. A perda mede quão longe a água está da temperatura desejada; o gradiente indica para qual lado girar cada torneira; o otimizador decide quanto girar. Repetir esse ciclo sobre o dataset (cada passagem completa é uma **época**, *epoch*) faz a temperatura convergir.

### 2.7 LLMs e inferência zero-shot

Um **LLM** (Large Language Model) pode estimar preços sem ter sido treinado nesse dataset, porque aprendeu durante o pré-treinamento um vasto conhecimento sobre produtos, marcas e faixas de preço. Essa modalidade se chama **zero-shot**: o modelo recebe apenas a instrução e o item, sem exemplos.

Um ponto sutil: o prompt pede explicitamente "*Respond with the price, no explanation*". Sem essa restrição, o modelo tende a justificar a resposta, e o parser do avaliador não consegue extrair um número.

### 2.8 Fine-tuning

**Fine-tuning** é continuar o treino de um modelo já pré-treinado com um conjunto menor e específico de exemplos, ajustando seus pesos para uma tarefa. No Dia 5, a abordagem é *supervisionada*: cada exemplo é uma conversa no formato `usuário → assistente`, em que o assistente responde com o preço real.

Como a OpenAI executa o treino em seus servidores, o resultado é um **modelo privado** identificado por um nome próprio (algo como `ft:gpt-4.1-nano:...:pricer`). Não há acesso aos pesos, apenas à API.

---

## 3. Stack Tecnológica e Bibliotecas

| Ferramenta | Onde aparece | Papel no projeto |
| --- | --- | --- |
| `datasets` (Hugging Face) | Dia 1 | Carrega o dataset bruto da Amazon com `load_dataset`. |
| `huggingface_hub` | Dias 1, 2, 3, 4, 5 | Autenticação com `login` e publicação/leitura de datasets com `push_to_hub` e `from_hub`. |
| `pricer` (módulo do curso) | Todos | Contém `Item` (estrutura central com `price`, `summary`, `full`, `weight`), `parse` (limpeza) e `evaluate` (métrica). |
| `pandas`, `numpy` | Dias 1, 3 | Manipulação tabular e operações vetorizadas, como a amostragem ponderada. |
| `matplotlib` | Dia 1 | Histogramas, gráficos de barras, pizza (donut) e dispersão. |
| `scikit-learn` | Dias 3, 4 | `CountVectorizer`, `HashingVectorizer`, `LinearRegression`, `RandomForestRegressor`, `train_test_split`, métricas. |
| `xgboost` | Dia 3 | Modelo de boosting com gradiente, mais rápido que o Random Forest em dados grandes. |
| `torch` | Dia 4 | Definição da rede, autograd, otimizador Adam, `DataLoader`, scheduler de *cosine annealing*. |
| `litellm` | Dias 2, 4 | Interface única para chamar LLMs de vários provedores (OpenAI, Anthropic, Google, xAI, Groq, Ollama) com o mesmo formato. |
| `groq` | Dia 2 | Cliente nativo para a API de *batch* do Groq, usada no pré-processamento em massa. |
| `openai` | Dia 5 | Cliente para upload de arquivos, criação de jobs de fine-tuning e inferência do modelo ajustado. |
| `tqdm` | Dias 1, 2, 4 | Barras de progresso em loops longos. |
| `python-dotenv` | Todos | Carrega chaves de API a partir de um arquivo `.env`, sem expô-las no código. |

Vale destacar a escolha do **litellm**: ela permite trocar o modelo com uma única string (`"openai/gpt-4.1-nano"`, `"anthropic/claude-opus-4-5"`, `"gemini/..."`) sem reescrever a lógica de chamada. Isso torna a comparação entre provedores barata e justa.

---

## 4. Arquitetura e Passo a Passo da Implementação

O projeto é uma **esteira de cinco estágios**, em que a saída de cada dia é a entrada do seguinte, publicada no Hugging Face Hub:

```
Dia 1: Amazon (bruto) ──parse + amostragem──> items_raw_full / items_raw_lite
Dia 2: items_raw ──LLM reescreve (batch)──> items_full / items_lite (com summary)
Dia 3: items_full ──features──> baselines e modelos clássicos (avaliação)
Dia 4: items_full ──vetorização──> rede neural PyTorch + LLMs zero-shot
Dia 5: items_full ──JSONL──> fine-tuning GPT-4.1 nano ──> modelo privado
```

### 4.1 Dia 1: Curadoria e publicação do dataset

O fluxo começa carregando uma categoria inteira do dataset:

```python
# Carrega os metadados brutos de produtos da categoria Appliances
dataset = load_dataset(
    "McAuley-Lab/Amazon-Reviews-2023",
    "raw_meta_Appliances",
    split="full",
    trust_remote_code=True,
)

# Converte cada registro em um objeto Item, descartando os inválidos
items = [parse(datapoint, "Appliances") for datapoint in tqdm(dataset)]
items = [item for item in items if item is not None]
```

A função `parse` retorna `None` para registros que não atendem aos critérios. Esse padrão, *parse ou descarte*, é mais seguro do que tentar corrigir registros ruins, porque evita carregar lixo silenciosamente.

A amostragem final é a parte mais instrutiva:

```python
np.random.seed(42)                       # reprodutibilidade
SIZE = 820_000

prices = np.array([it.price for it in items], dtype=float)
categories = np.array([it.category for it in items])

# Normaliza o preço para [0, 1]; p**2 dá mais peso a itens caros
p = (prices - prices.min()) / (prices.max() - prices.min() + 1e-9)
w = p**2

# Ajustes manuais de balanceamento por categoria
w[categories == "Tools_and_Home_Improvement"] *= 0.5
w[categories == "Automotive"] *= 0.05

w = w / w.sum()                          # vira distribuição de probabilidade
idx = np.random.choice(len(items), size=SIZE, replace=False, p=w)
sample = [items[i] for i in idx]
```

Note o `replace=False`: cada item aparece no máximo uma vez. E o `+ 1e-9` no denominador evita divisão por zero caso todos os preços sejam iguais, um cuidado pequeno, mas típico de código de produção.

Por fim, o dataset é dividido e publicado:

```python
train = sample[:800_000]
val   = sample[800_000:810_000]
test  = sample[810_000:]

Item.push_to_hub(full, train, val, test)   # versão completa
# versão "lite" menor para experimentação rápida
Item.push_to_hub(lite, train[:20_000], val[:1_000], test[:1_000])
```

Dois detalhes importantes. Primeiro, o embaralhamento (`random.shuffle`) é feito *depois* da amostragem ponderada, para que as partições não herdem alguma ordem residual. Segundo, a versão *lite* é gerada a partir dos mesmos dados, o que permite testar todo o pipeline com custo quase zero.

### 4.2 Dia 2: Reescrita de descrições com LLM em lote

Aqui o LLM entra como ferramenta de transformação. O prompt de sistema define um formato rígido:

```python
SYSTEM_PROMPT = """Create a concise description of a product. Respond only in this format. Do not include part numbers.
Title: Rewritten short precise title
Category: eg Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features"""
```

Restrições como "*Respond only in this format*" e "*Do not include part numbers*" são o que tornam a saída utilizável por código. Quanto mais estruturado o formato, mais fácil validar e processar a resposta.

Para processar milhares de itens com custo menor, o projeto usa a **API de batch** do Groq. O formato de cada linha do arquivo é:

```python
def make_jsonl(item):
    # Cada linha é uma requisição independente, identificada por custom_id
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item.full},
        ],
        "reasoning_effort": "low",       # menos "raciocínio" oculto = mais barato
    }
    line = {"custom_id": str(item.id), "method": "POST",
            "url": "/v1/chat/completions", "body": body}
    return json.dumps(line)
```

O `custom_id` é a chave que permite reconciliar a resposta com o item original, já que o processamento em lote não garante a ordem de retorno. Essa é talvez a lição mais importante do dia: **em processamento assíncrono, todo resultado precisa carregar uma identidade para ser associado à entrada.**

A classe `Batch` do módulo `pricer` encapsula o fluxo completo: divide os itens em grupos de 1.000, envia cada grupo, monitora e coleta os resultados. Ao final, cada item recebe o campo `summary`:

```python
for line in f:
    json_line = json.loads(line)
    id = int(json_line["custom_id"])
    summary = json_line["response"]["body"]["choices"][0]["message"]["content"]
    items[id].summary = summary
```

Por fim, o notebook remove campos que não serão mais necessários (`full` e `id`) antes de publicar. Manter o dataset enxuto reduz custo de armazenamento e evita vazamento acidental de informações de processamento intermediário.

### 4.3 Dia 3: Avaliação, baselines e machine learning tradicional

O Dia 3 começa com uma disciplina fundamental: **sempre medir contra algo simples**.

**Baseline 1: chute aleatório.** `random.randrange(1, 1000)`. Serve para calibrar a escala: qualquer modelo real deve ser muito melhor que isso.

**Baseline 2: média constante.** Prever sempre a média do treino. Parece trivial, mas é um piso muito competitivo para métricas de erro absoluto em distribuições de preço assimétricas.

```python
training_average = sum(training_prices) / len(training_prices)

def constant_pricer(item):
    return training_average
```

**Modelo 3: regressão linear com features manuais.** Três atributos numéricos extraídos de cada item:

```python
def get_features(item):
    return {
        "weight": item.weight,
        "weight_unknown": 1 if item.weight == 0 else 0,   # peso ausente vira flag
        "text_length": len(item.summary),
    }
```

A flag `weight_unknown` é um truque clássico: peso `0` poderia ser interpretado como "produto muito leve", quando na verdade significa "dado faltando". Separar as duas informações evita que o modelo aprenda uma relação falsa.

**Modelo 4: regressão linear sobre Bag of Words.** Aqui o texto inteiro vira vetor:

```python
np.random.seed(42)
vectorizer = CountVectorizer(max_features=2000, stop_words="english")
X = vectorizer.fit_transform(documents)

regressor = LinearRegression()
regressor.fit(X, prices)

def natural_language_linear_regression_pricer(item):
    x = vectorizer.transform([item.summary])
    return max(regressor.predict(x)[0], 0)   # preço não pode ser negativo
```

Perceba o `max(..., 0)`: regressão linear pode produzir valores negativos, que não fazem sentido para preço. Clampear a saída é uma correção pragmática, e deve ser aplicada em todos os modelos da esteira.

**Modelo 5: Random Forest.** Treinado sobre um subconjunto de 15.000 exemplos, por custo computacional:

```python
subset = 15_000
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=4)
rf_model.fit(X[:subset], prices[:subset])
```

`n_estimators=100` define o número de árvores e `n_jobs=4` paraleliza o treino. Como as árvores são independentes entre si, o Random Forest escala bem em CPU.

**Modelo 6: XGBoost.** Com 1.000 árvores e taxa de aprendizado `0.1`, treinado sobre o dataset completo:

```python
xgb_model = xgb.XGBRegressor(n_estimators=1000, random_state=42,
                             n_jobs=4, learning_rate=0.1)
xgb_model.fit(X, prices)
```

A diferença de tempo entre os dois é o argumento central para usar boosting em escala. O próprio notebook registra que o Random Forest sobre 800 mil exemplos levou cerca de **15 horas** e alcançou um erro médio de **US$ 56,40**. O XGBoost, por ser mais rápido, torna viável treinar sobre o dataset inteiro com iterações rápidas.

### 4.4 Dia 4: Rede neural em PyTorch e LLMs de fronteira

O Dia 4 faz duas coisas em paralelo: constrói uma rede neural do zero e testa LLMs sem treino.

**Vetorização para rede neural.** O `HashingVectorizer` substitui o `CountVectorizer` porque não precisa de vocabulário, o que facilita o uso em produção:

```python
vectorizer = HashingVectorizer(n_features=5000, stop_words="english", binary=True)
X = vectorizer.fit_transform(documents)
```

**Arquitetura.** Oito camadas lineares, com ReLU entre elas:

```python
class NeuralNetwork(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, 128)
        self.layer2 = nn.Linear(128, 64)
        # ... camadas 3 a 7, todas 64 -> 64 ...
        self.layer8 = nn.Linear(64, 1)     # saída: um único número, o preço
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.layer1(x))
        out = self.relu(self.layer2(out))
        # ... repetição até a camada 7 ...
        return self.layer8(out)            # sem ReLU na saída: preço pode ser qualquer valor real
```

Repare que a última camada não tem ativação. Isso é intencional: a saída é um valor de regressão, não uma probabilidade. Aplicar ReLU ali restringiria o modelo a valores não negativos de forma implícita.

**O loop de treino**, que é o coração do aprendizado:

```python
loss_function = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(EPOCHS):
    model.train()
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()              # 0. zera gradientes acumulados
        outputs = model(batch_X)           # 1. forward pass
        loss = loss_function(outputs, batch_y)   # 2. cálculo da perda
        loss.backward()                    # 3. backward pass (gradientes)
        optimizer.step()                   # 4. atualização dos pesos

    model.eval()                           # desliga dropout/batchnorm (se houvesse)
    with torch.no_grad():                  # sem gradientes na validação: economiza memória
        val_loss = loss_function(model(X_val), y_val)
```

O `optimizer.zero_grad()` é facilmente esquecido e causa um dos bugs mais comuns em PyTorch: sem ele, os gradientes de iterações anteriores se acumulam. E o bloco `torch.no_grad()` na validação não é apenas uma otimização de memória; ele garante que nenhum gradiente seja calculado onde não deve.

Um detalhe de engenharia: o notebook importa `CosineAnnealingLR`, mas não o utiliza no código apresentado. É um scheduler que reduz a taxa de aprendizado ao longo do treino seguindo uma curva cossenoidal, e vale conhecê-lo para a próxima iteração do projeto.

**Os LLMs de fronteira.** Cada modelo é avaliado com o mesmo prompt, o mesmo conjunto de teste e a mesma métrica, o que torna a comparação justa:

```python
def messages_for(item):
    message = f"Estimate the price of this product. Respond with the price, no explanation\n\n{item.summary}"
    return [{"role": "user", "content": message}]

def claude_opus_4_5(item):
    response = completion(model="anthropic/claude-opus-4-5", messages=messages_for(item))
    return response.choices[0].message.content
```

Graças ao litellm, trocar de provedor exige alterar apenas a string do modelo. O notebook testa, entre outros, `gpt-4.1-nano`, `claude-opus-4-5`, `gemini-3-pro-preview` (com `reasoning_effort='low'`), um modelo Gemini Flash Lite, `grok-4-1-fast-non-reasoning` (com `seed=42`) e `gpt-5.1` com `reasoning_effort='high'`.

Uma nota sobre a execução: `evaluate(..., size=50, workers=2)` limita o número de exemplos e o paralelismo para respeitar limites de taxa (*rate limits*) do provedor. Esse parâmetro é prático: um avaliador que dispara centenas de chamadas simultâneas pode ser bloqueado ou gerar custos inesperados.

### 4.5 Dia 5: Fine-tuning de um modelo de fronteira

Este é o estágio mais avançado da esteira. O objetivo é ensinar o GPT-4.1 nano, um modelo pequeno e barato, a estimar preços no estilo do dataset.

**Passo 1: preparar o JSONL.** Cada exemplo vira uma conversa completa, com a resposta do assistente sendo o preço real:

```python
def messages_for(item):
    message = f"Estimate the price of this product. Respond with the price, no explanation\n\n{item.summary}"
    return [
        {"role": "user", "content": message},
        {"role": "assistant", "content": f"${item.price:.2f}"},   # o alvo do treino
    ]
```

Note que a formatação `$XX.XX` é ensinada explicitamente. Assim, o modelo aprende a responder no mesmo padrão em que o avaliador espera ler o valor.

**Passo 2: subir os arquivos e criar o job:**

```python
train_file = openai.files.create(file=f, purpose="fine-tune")
validation_file = openai.files.create(file=f, purpose="fine-tune")

openai.fine_tuning.jobs.create(
    training_file=train_file.id,
    validation_file=validation_file.id,
    model="gpt-4.1-nano-2025-04-14",
    seed=42,                                  # reprodutibilidade
    hyperparameters={"n_epochs": 1, "batch_size": 1},
    suffix="pricer",                          # nome legível no modelo final
)
```

O conjunto de validação é essencial: ele permite à OpenAI acompanhar a perda fora da amostra de treino e detectar *overfitting* durante o job.

**Passo 3: inferência e avaliação.** Depois que o job termina, o nome do modelo ajustado é recuperado e usado como qualquer outro modelo:

```python
def gpt_4__1_nano_fine_tuned(item):
    response = openai.chat.completions.create(
        model=fine_tuned_model_name,
        messages=test_messages_for(item),
        max_tokens=7,                          # a resposta é só um preço: limitar tokens corta custo
    )
    return response.choices[0].message.content
```

O `max_tokens=7` é uma escolha de custo e latência. Como a saída esperada é algo como `$123.45`, limitar a geração impede que o modelo se alongue caso regrida para o comportamento de conversa.

**Resultados registrados no notebook** (erro médio em dólares, quanto menor, melhor):

| Configuração | Exemplos de treino | Erro médio |
| --- | --- | --- |
| GPT-4.1 mini | 200 | 96,58 |
| GPT-4.1 mini | 2.000 | 79,29 |
| GPT-4.1 nano | 2.000 | 82,26 |
| GPT-4.1 nano | 20.000 | 67,75 |

A leitura desses números exige cuidado. Mais dados melhoram o resultado, como esperado, mas o ganho não é linear, e o custo cresce junto. Além disso, o notebook indica que a própria equipe do curso chegou a usar 20.000 exemplos, enquanto o código ativo treina com 100 exemplos e uma época. São configurações diferentes, e a comparação deve ser feita com essa ressalva em mente.

---

## 5. Boas Práticas, Armadilhas e Otimizações

### 5.1 Dados e avaliação

- **Reprodutibilidade em todo lugar.** O projeto fixa `np.random.seed(42)`, `random.seed(42)`, `random_state=42` e `seed=42` (inclusive no fine-tuning). Sem isso, comparar dois experimentos não tem sentido.
- **Separação rigorosa entre treino, validação e teste.** O conjunto de teste é tocado apenas na avaliação final. Ajustar hiperparâmetros olhando o teste é uma forma sutil de *data leakage*.
- **Cuidado com a amostragem ponderada.** Ela altera a distribuição de preços. O modelo aprenderá sobre o dataset reamostrado, não sobre o catálogo real da Amazon. Isso precisa estar documentado.
- **Ruído de rótulo.** Preços de catálogo podem estar desatualizados, em promoção ou em moeda errada. Um modelo treinado nesses dados aprende esse ruído.

### 5.2 Armadilhas no código observadas nos notebooks

- **Abertura de arquivo binário com encoding.** No Dia 2, o código usa `open(..., "rb", encoding="utf-8")`. O modo binário não aceita o argumento `encoding` e gera erro. O correto é `open(..., "rb")` ou `open(..., "r", encoding="utf-8")`, conforme o caso.
- **Comentários desalinhados com o código.** No Dia 3, o comentário diz "1.000 palavras mais comuns", mas o `CountVectorizer` usa `max_features=2000`, e o fatiamento `[1000:1020]` apenas exibe uma amostra do meio do vocabulário. Comentários que mentem são tão perigosos quanto código errado; atualize-os junto com o código.
- **Nome de função que não corresponde ao modelo.** No Dia 4, a função `gemini_2__5_flash_lite` chama `gemini/gemini-3.1-flash-lite`. Quem ler o histórico de experimentos vai interpretar mal o resultado. Nomeie funções pelo modelo real.
- **Rede neural sem `model.eval()` na inferência.** A função `neural_network` chama `model.eval()` antes de prever. Esquecer isso não quebra a rede do notebook (ela não tem dropout), mas quebraria em arquiteturas com essas camadas.
- **Saída negativa de regressão.** Tanto a regressão linear quanto a rede neural podem prever preços negativos. O `max(..., 0)` deve estar presente em todo pricer.
- **Parse de resposta frágil.** No Dia 5, a saída do modelo é tratada como string. Se o modelo responder "Approximately $45", a conversão falha. Em produção, use uma expressão regular ou um formato de saída estruturado e valide antes de usar.

### 5.3 Custos e performance

- **Teste com o lite antes do full.** A versão `LITE_MODE = True` custa menos de US$ 1 no pré-processamento, contra cerca de US$ 30 da versão completa, segundo o notebook. Desenvolva o pipeline inteiro no lite e só então escale.
- **Use a API de batch quando não houver urgência.** O processamento em lote do Dia 2 é mais barato e tolerante a falhas do que chamadas síncronas em loop.
- **Limite `max_tokens`** quando a saída for curta e previsível, como no fine-tuning do Dia 5.
- **Escolha o modelo pelo custo-benefício.** Os resultados do Dia 4 mostram que modelos de fronteira não são automaticamente os melhores para essa tarefa. Um modelo pequeno ajustado pode superar um modelo grande usado sem treino.
- **Controle o paralelismo com LLMs.** O parâmetro `workers` do avaliador existe para respeitar *rate limits*. Excesso de chamadas simultâneas gera erros 429 e desperdício.
- **Para tabular, árvores ainda vencem.** O próprio material registra que Random Forest e XGBoost são competitivos. Não aplique LLMs ou redes neurais por reflexo quando um modelo clássico resolve.

### 5.4 Segurança e engenharia

- **Nunca escreva chaves no código.** O projeto carrega `HF_TOKEN`, `GROQ_API_KEY` e as chaves de OpenAI a partir de variáveis de ambiente, via `load_dotenv`.
- **Credenciais no `login` do Hugging Face** são salvas no Git (`add_to_git_credential=True`). Em máquinas compartilhadas, avalie se isso é aceitável.
- **Remova arquivos temporários com dados sensíveis.** Os CSVs e JSONLs gerados contêm descrições de produtos. Em projetos reais, trate-os como dados de treino e aplique a mesma política de acesso.
- **Versione o dataset.** O projeto publica versões nomeadas (`items_raw_full`, `items_full`, `items_lite`), o que permite reproduzir qualquer experimento depois.

---

## 6. Resumo Executivo e Checklist de Revisão

**Resumo.** O capstone "The Price Is Right" ensina que estimar preços a partir de descrições é um problema de engenharia de dados tanto quanto de modelagem. A esteira de cinco dias começa pela curadoria e amostragem do dataset, passa pela padronização de textos com LLMs em lote, estabelece uma escada de baselines que vai da média constante às redes neurais, compara LLMs de fronteira usados sem treino e termina com o fine-tuning de um modelo pequeno e barato. O aprendizado central é que a qualidade dos dados e a disciplina de avaliação (baselines, conjuntos separados, seeds fixas, métrica interpretável em dólares) pesam mais do que a sofisticação do modelo escolhido.

### Checklist do Engenheiro

1. **Antes de modelar, meça a distribuição.** Histogramas de preço, contagem por categoria e dispersões de features mostram atalhos e vieses que o modelo herdaria.
2. **Sempre tenha um baseline.** Chute aleatório, média constante e regressão linear simples definem o piso que qualquer modelo novo precisa superar.
3. **Padronize a saída de LLMs com formato explícito e identificadores.** Use `custom_id` em processamento em lote e valide o formato antes de usar a resposta.
4. **Escolha entre modelo clássico, rede neural e LLM pelo problema.** Para dados tabulares ou textos com termos discriminativos, árvores de boosting são fortes e baratas. LLMs brilham quando há conhecimento de mundo a explorar.
5. **Compare com a mesma métrica, mesmo conjunto de teste e mesma semente.** Só assim um número de US$ 67,75 pode ser comparado a um de US$ 82,26.
6. **Controle custo e reprodutibilidade no fine-tuning.** Use `seed`, limite `max_tokens`, mantenha conjunto de validação separado e documente o número de exemplos e épocas usados em cada experimento.