# Capítulo 8: "The Price Is Right" — Agentes Autônomos, RAG e Deploy em Produção

## 1. Visão Geral e Objetivo do Módulo

O Capítulo 8 é o encerramento do projeto. Até aqui, construímos um estimador de preços: primeiro com baselines, depois com redes neurais, LLMs de fronteira e modelos ajustados. Agora o objetivo muda de nível. Queremos um **sistema agentic**, capaz de encontrar ofertas sozinho, avaliar se são boas, decidir o que fazer e avisar uma pessoa, com a menor intervenção humana possível.

Esse salto resolve problemas reais de engenharia de IA:

- **Serviço de modelo em nuvem**: um modelo treinado precisa estar disponível como serviço, com escalonamento e custo controlado. Aqui isso é feito com Modal.
- **Recuperação de informação antes da geração (RAG)**: em vez de confiar apenas no conhecimento do modelo, buscamos produtos semelhantes em um banco de 800 mil itens e os enviamos como contexto.
- **Combinação de modelos (ensemble)**: diferentes estimadores têm pontos fortes distintos. Combiná-los costuma ser mais robusto do que escolher um só.
- **Agentes com ferramentas**: o LLM não só responde texto, mas decide quando chamar funções, como uma ferramenta de busca ou de notificação.
- **Interface para uso humano**: um painel com Gradio, que mostra as oportunidades encontradas.

O capítulo também marca uma mudança de mentalidade. Nos módulos anteriores, a pergunta era "qual modelo erra menos?". Aqui a pergunta é "como montar um sistema que funciona de forma confiável, mesmo quando um componente falha?".

Uma observação de transparência: o código dos agentes (`agents/`, `deal_agent_framework.py`, `price_is_right.py`) não foi enviado. Este capítulo se baseia nos notebooks de cada dia, que mostram como os componentes são usados e testados. Detalhes internos das classes são descritos pelo seu papel, não pela implementação.

---

## 2. Fundamentos Teóricos e Conceitos-Chave

### 2.1 Serviço de modelo serverless

Um modelo de linguagem pode precisar de uma GPU para responder em tempo razoável. Manter essa GPU ligada o tempo todo é caro. A alternativa é o modelo **serverless**: a infraestrutura sobe quando há requisição e desce depois de um período de inatividade. O custo é pago por uso.

O trade-off é o **cold start**. Se o contêiner estiver desligado, a primeira chamada demora para acordá-lo. O notebook do Dia 1 registra isso: o primeiro build pode levar até 10 minutos, chamadas seguintes caem para cerca de 30 segundos se for preciso acordar o contêiner, ou 2 segundos se ele já estiver quente.

Esse comportamento é controlado pelo parâmetro de escalonamento (`MIN_CONTAINERS`, `scaledown_window`), que determina quanto tempo um contêiner fica ativo após a última chamada. Manter um contêiner sempre ativo elimina o cold start, mas consome créditos continuamente.

### 2.2 Embeddings e busca semântica

Um **embedding** é um vetor numérico que representa o significado de um texto. Textos com sentido parecido ficam próximos no espaço vetorial, mesmo que usem palavras diferentes.

No Dia 2, o modelo `all-MiniLM-L6-v2` converte cada descrição de produto em um vetor de **384 dimensões**. Ele roda localmente e é gratuito, o que permite que os dados nunca saiam da máquina. O notebook compara essa opção com embeddings da OpenAI, que são fechados e pagos.

### 2.3 Banco vetorial e RAG

**RAG** (*Retrieval Augmented Generation*) é uma técnica de inferência, não de treino. A ideia é simples:

1. Transforme a pergunta em um vetor.
2. Busque no banco vetorial os itens mais semelhantes.
3. Inclua esses itens, com seus preços, no prompt do modelo.
4. Peça ao modelo que estime o preço, agora com exemplos concretos.

O **Chroma** é o banco vetorial usado. Cada registro guarda o vetor, o texto original e metadados, como categoria e preço. Os metadados são o que torna o RAG útil para este problema: o modelo vê produtos parecidos e seus preços reais, e pode raciocinar por analogia.

Uma analogia: pedir a um avaliador de imóveis que estime o valor de uma casa é uma coisa. Entregar a ele três casas vendidas no mesmo bairro, com metragem parecida, é outra. O RAG é a segunda situação.

### 2.4 Por que RAG em vez de treino

O Capítulo 7 mostrou que um modelo ajustado com dados específicos pode superar modelos maiores. O Capítulo 8 usa uma estratégia complementar: **técnicas de inferência**. A vantagem é que a base de conhecimento pode ser atualizada sem retreinar nada. Adicionar produtos novos ao Chroma é uma operação barata. Retreinar um modelo não é.

### 2.5 Ensemble

Um **ensemble** combina as predições de vários modelos. Se os erros forem razoavelmente independentes, a média tende a ser mais precisa que qualquer modelo isolado. O Capítulo 8 combina três estimadores com pesos fixos:

```
preço_final = 0.8 × GPT-5.1 com RAG + 0.1 × Especialista (Llama ajustado) + 0.1 × Rede neural profunda
```

O peso maior fica com o modelo de fronteira com RAG, que é o estimador mais forte em conhecimento de mundo. Os outros dois entram como correções com menor influência.

### 2.6 Agentes e chamada de ferramentas

Um **agente** é um LLM em um laço: ele observa o estado, decide uma ação, executa e observa o resultado. A chamada de ferramentas (*tool calling*) é o mecanismo que permite isso. Em vez de responder com texto, o modelo devolve um pedido estruturado como "chame `scan_the_internet_for_bargains` sem argumentos".

O notebook do Dia 4 implementa esse laço de forma explícita:

```python
done = False
while not done:
    response = openai.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    if response.choices[0].finish_reason == "tool_calls":
        message = response.choices[0].message
        results = handle_tool_call(message)     # executa as ferramentas pedidas
        messages.append(message)                # registra o pedido do modelo
        messages.extend(results)                # registra o resultado de cada ferramenta
    else:
        done = True                             # o modelo respondeu em texto: fim
```

Esse padrão é o coração de qualquer agente. A cada volta, o histórico cresce com o que o modelo pediu e com o que obteve de volta. O modelo então decide o próximo passo.

### 2.7 Saídas estruturadas

Um agente que depende de texto livre é frágil. No Dia 3, o `ScannerAgent` pede ao modelo uma resposta no formato de um modelo Pydantic (`DealSelection`), por meio de `response_format`. O resultado já chega como objeto validado, com campos tipados, e não como string para ser analisada com expressões regulares.

### 2.8 Notificações e interface

O sistema precisa agir de forma que um humano perceba. Para isso existem dois canais:

- **Push notifications** pelo Pushover, que entrega mensagens no celular.
- **Interface Gradio**, onde as oportunidades aparecem em uma tabela e podem ser selecionadas para receber um alerta.

---

## 3. Stack Tecnológica e Bibliotecas

| Ferramenta | Papel no projeto |
| --- | --- |
| **Modal** | Hospeda o modelo ajustado (Llama) e o serviço de preço como funções serverless com GPU. Permite `deploy` e chamadas remotas com `.remote()`. |
| **Llama 3.2** (via Modal) | Pré-processador padrão das descrições; também serve de base do `SpecialistAgent`. |
| **Groq** (`groq/openai/gpt-oss-20b`) | Alternativa de pré-processador, configurada por variável de ambiente. |
| **OpenAI (`gpt-5.1`, `gpt-5-mini`)** | Modelo de fronteira do `FrontierAgent` (com RAG) e do planejador autônomo. `gpt-5-mini` faz a extração do `ScannerAgent`. |
| **LiteLLM** | Interface única para chamar `gpt-5.1` no RAG, com parâmetros como `reasoning_effort` e `seed`. |
| **sentence-transformers** (`all-MiniLM-L6-v2`) | Gera os embeddings de 384 dimensões das descrições de produtos. |
| **ChromaDB** | Banco vetorial persistente (`products_vectorstore`) com os produtos de treino. |
| **scikit-learn (TSNE)** | Reduz os vetores para duas dimensões, para visualização. |
| **Plotly** | Gráfico interativo dos embeddings. |
| **PyTorch** | Carrega e executa a rede neural profunda do Capítulo 6 (`deep_neural_network.pth`). |
| **Pydantic** (inferido) | Define `ScrapedDeal`, `DealSelection` e outros modelos de dados, com `model_dump_json`. |
| **Gradio** | Interface web com `gr.Blocks`, `gr.State`, `gr.Dataframe` e eventos de seleção. |
| **Pushover** | Envia notificações push para o celular. |
| **requests** | Faz as chamadas HTTP à API do Pushover e ao scraping de feeds. |
| **python-dotenv** | Carrega chaves e configurações do `.env`. |
| **uv** | Gerenciador de ambiente e execução do projeto (`uv run`). |

Vale notar a convivência de fornecedores: OpenAI, Groq, Modal, Pushover e o Hugging Face. Cada um entra por uma razão específica. Isso exige atenção com credenciais e com custos de cada serviço.

---

## 4. Arquitetura e Passo a Passo da Implementação

A arquitetura final tem quatro agentes e um orquestrador:

```
          ┌──────────────── ScannerAgent (RSS/scraping + gpt-5-mini) ──────┐
          │                                                                │
Internet ─┤                                                                ├─> Deal (oferta candidata)
          └────────────────────────────────────────────────────────────────┘
                                                                           │
                                    ┌──────────────────────────────────────┘
                                    ▼
                  AutonomousPlanningAgent (gpt-5.1 + ferramentas)
                    │                  │                       │
             scan_the_internet   estimate_true_value    notify_user_of_deal
                                    │                       │
                        FrontierAgent (RAG + Chroma)   MessagingAgent (Pushover)
                        SpecialistAgent (Modal)
                        DNN (PyTorch)
```

### 4.1 Dia 1: Modal e o SpecialistAgent

O primeiro passo é colocar o modelo ajustado do Capítulo 7 em produção. O notebook segue um roteiro em etapas:

1. **Autenticação no Modal**, com tokens de API salvos em `.env` ou configurados pela CLI.
2. **Teste local e remoto** de uma função simples (`hello.local()` versus `hello.remote()`). Essa separação é fundamental: o código local valida a lógica antes de gastar créditos em nuvem.
3. **Região específica**, com `@app.function(region="eu")`, para reduzir latência ou atender exigências de residência de dados, com custo ligeiramente maior.
4. **Segredo do Hugging Face** configurado no Modal, com o nome `huggingface-secret` e a chave `HF_TOKEN`. O notebook alerta que essa é a fonte mais comum de confusão.
5. **Ephemeral app versus deployed app**: `app.run()` executa sob demanda e encerra; `modal deploy` publica o serviço, que fica disponível para qualquer chamada posterior.
6. **Classe com estado** (`modal.Cls`): o modelo é carregado uma vez por contêiner, não a cada chamada. Isso é o que torna o serviço viável.

O agente em si é simples de usar:

```python
agent = SpecialistAgent()
agent.price("iPhone 10")
```

Por trás dessa chamada, o `SpecialistAgent` envia a descrição ao serviço `pricer-service` no Modal. A lógica de negócio fica fora do agente, e o agente é apenas um adaptador.

Um detalhe de custo: a versão `pricer_service2` usa uma classe com parâmetro `MIN_CONTAINERS`. Mantê-lo em `1` elimina o cold start, mas gera cobrança contínua. O notebook sugere `update_autoscaler(scaledown_window=1200)` para manter o contêiner ativo por 20 minutos e reduzir o custo de cada uso.

### 4.2 Dia 2: RAG, FrontierAgent e EnsembleAgent

Este é o dia mais denso do capítulo. A sequência é:

**Carregamento e vetorização.** O dataset de 800 mil itens de treino é carregado e cada descrição é transformada em vetor:

```python
encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
vector = encoder.encode(["A proficient AI engineer..."])[0]
print(vector.shape)   # (384,)
```

**Carga no Chroma em lotes.** Em vez de vetorizar tudo de uma vez, o código processa blocos de 1.000 itens. Isso limita o uso de memória e permite acompanhar o progresso:

```python
for i in tqdm(range(0, len(train), 1000)):
    documents = [item.summary for item in train[i: i+1000]]
    vectors = encoder.encode(documents).astype(float).tolist()
    metadatas = [{"category": item.category, "price": item.price} for item in train[i: i+1000]]
    ids = [f"doc_{j}" for j in range(i, i+1000)]
    collection.add(ids=ids, documents=documents, embeddings=vectors, metadatas=metadatas)
```

Dois pontos merecem atenção. Os **metadados** carregam o preço, o que permite que o RAG mostre ao modelo o valor real dos vizinhos. E os **IDs** precisam ser únicos. O padrão `doc_{j}` garante isso ao usar o índice global, não o índice do lote.

**Visualização dos embeddings.** O notebook usa TSNE para projetar os vetores em duas dimensões e colorir os pontos por categoria. É uma ferramenta de diagnóstico: se categorias diferentes se misturam no mapa, o embedding talvez não separe bem o domínio. O próprio notebook alerta que 10.000 pontos é um limite seguro, e que 800 mil pode travar a máquina.

**O FrontierAgent com RAG.** Para cada produto, o sistema busca os itens mais semelhantes e monta o contexto:

```python
def messages_for(item, similars, prices):
    message = f"Estimate the price of this product. Respond with the price, no explanation\n\n{item.summary}\n\n"
    message += make_context(similars, prices)   # descrições e preços dos vizinhos
    return [{"role": "user", "content": message}]

def gpt_5__1_rag(item):
    documents, prices = find_similars(item)
    response = completion(model="gpt-5.1", messages=messages_for(item, documents, prices),
                          reasoning_effort="none", seed=42)   # seed fixa para reprodutibilidade
    return response.choices[0].message.content
```

A função `find_similars` e `make_context` estão no trecho truncado do notebook, mas o fluxo é claro: buscar vizinhos, extrair preços, formatá-los no prompt.

Observe o `reasoning_effort="none"`. Para uma tarefa de estimativa com contexto rico, o raciocínio extra não necessariamente melhora o resultado, e custa tokens e tempo.

**Extração do número.** A resposta do modelo é texto livre, então um parser extrai o valor:

```python
def get_price(reply):
    reply = reply.replace("$", "").replace(",", "")
    match = re.search(r"[-+]?\d*\.\d+|\d+", reply)
    return float(match.group()) if match else 0
```

Esse parser é tolerante: aceita "$1,299.99", "Approx. 45" ou "45 dólares". Quando não encontra número, devolve `0`, o que é um sinal de falha que deve ser monitorado, porque zero é um preço plausível em outros contextos.

**O EnsembleAgent.** Combina os três estimadores:

```python
def ensemble(item):
    price1 = get_price(gpt_5__1_rag(item))     # FrontierAgent com RAG
    price2 = specialist(item)                  # Llama ajustado no Modal
    price3 = deep_neural_network(item)         # rede neural do Capítulo 6
    return price1 * 0.8 + price2 * 0.1 + price3 * 0.1
```

Os pesos são fixos. O código não mostra uma busca por pesos ótimos. Com três estimadores, uma grade simples de pesos sobre o conjunto de validação seria um próximo passo natural, desde que os dados de validação sejam separados do teste.

### 4.3 Dia 3: ScannerAgent e MessengerAgent

O Dia 3 introduz a parte de **descoberta** de ofertas.

**Coleta.** `ScrapedDeal.fetch` busca ofertas de fontes de feeds RSS. Cada oferta é descrita com `describe()`, que gera um texto padronizado para o modelo.

**Seleção com saída estruturada.** O `ScannerAgent` pede ao `gpt-5-mini` que escolha as cinco ofertas com a descrição mais detalhada e um preço claro:

```python
response = openai.chat.completions.parse(
    model=MODEL,                       # gpt-5-mini
    messages=messages,
    response_format=DealSelection,     # modelo Pydantic: a saída já vem validada
    reasoning_effort="minimal",
)
results = response.choices[0].message.parsed
```

O prompt de sistema tem regras importantes. A mais relevante é o cuidado com ofertas do tipo "$XXX off" ou "reduzido em $XXX": isso não é o preço do produto, é o desconto. Sem essa instrução, o modelo tende a confundir valor de desconto com preço, e o erro se propaga para toda a análise.

Também é importante a regra "*Only respond with products when you are highly confident about the price*". Em sistemas de decisão, é melhor não responder do que responder com confiança errada. A instrução "*Include exactly 5 deals, no more*" controla o tamanho da saída.

**Notificação.** O `MessagingAgent` encapsula o envio:

```python
agent = MessagingAgent()
agent.push("SUCH A MASSIVE DEAL!!")
agent.notify("A special deal on Samsung 60 inch LED TV", 300, 1000, "www.samsung.com")
```

Por trás, `push` faz um POST para a API do Pushover com as credenciais `PUSHOVER_USER` e `PUSHOVER_TOKEN`:

```python
def push(message):
    payload = {"user": pushover_user, "token": pushover_token, "message": message}
    requests.post(pushover_url, data=payload)
```

Esse trecho funciona, mas tem uma lacuna: não verifica o status da resposta nem define um `timeout`. Se a API falhar ou travar, o agente não percebe. Em produção, vale checar `response.raise_for_status()` e definir um tempo limite.

### 4.4 Dia 4: AutonomousPlanningAgent

Este é o núcleo agentic do projeto. O notebook começa com um exercício didático: as três funções são **falsas**, com resultados fixos, para validar o laço de chamada de ferramentas antes de conectar sistemas reais.

**Definição das ferramentas.** Cada ferramenta tem um JSON Schema que descreve o nome, a finalidade e os parâmetros. O modelo lê essas descrições para decidir quando usar cada uma. Por isso, a descrição importa tanto quanto o código:

```python
notify_function = {
    "name": "notify_user_of_deal",
    "description": "Send the user a push notification about the single most compelling deal; only call this one time",
    "parameters": {
        "type": "object",
        "properties": {
            "description": {"type": "string", ...},
            "deal_price": {"type": "number", ...},
            "estimated_true_value": {"type": "number", ...},
            "url": {"type": "string", ...},
        },
        "required": ["description", "deal_price", "estimated_true_value", "url"],
        "additionalProperties": False,
    },
}
```

A frase "*only call this one time*" é uma instrução comportamental dentro da descrição da ferramenta. Ela reduz o risco de o agente disparar várias notificações. E `additionalProperties: False` impede que o modelo invente parâmetros extras.

**Execução das chamadas.** A função `handle_tool_call` localiza a ferramenta pelo nome e executa:

```python
def handle_tool_call(message):
    results = []
    for tool_call in message.tool_calls:
        tool_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)
        tool = globals().get(tool_name)
        result = tool(**arguments) if tool else {}
        results.append({"role": "tool", "content": json.dumps(result),
                        "tool_call_id": tool_call.id})
    return results
```

Há um ponto de segurança aqui. `globals().get(tool_name)` executa qualquer função cujo nome o modelo fornecer e que exista no escopo global. Isso é aceitável em um notebook de estudo, mas em produção o correto é um dicionário explícito de ferramentas permitidas: `TOOLS = {"scan_the_internet_for_bargains": scan_fn, ...}`. Assim, o modelo só consegue chamar o que foi autorizado.

**O planejador.** O prompt de sistema define o objetivo, e o do usuário define o procedimento esperado:

```python
system_message = "You find great deals on bargain products using your tools, and notify the user of the best bargain."
user_message = """
First, use your tool to scan the internet for bargain deals. Then for each deal, use your tool to estimate its true value.
Then pick the single most compelling deal where the price is much lower than the estimated true value, and use your tool to notify the user.
Then just reply OK to indicate success.
"""
```

Essa separação entre papel (system) e tarefa (user) é uma boa prática. O procedimento em etapas ajuda o modelo a organizar as chamadas, embora o agente tenha liberdade para decidir a ordem exata.

**Trocar o fake pelo real.** Depois da validação, cada função falsa é substituída pela real: `scan_the_internet_for_bargains` usa o `ScannerAgent`, `estimate_true_value` usa o `FrontierAgent` com a base de RAG, e `notify_user_of_deal` usa o `MessagingAgent`. A lógica do laço não muda. É isso que torna o design modular: o agente não depende de como cada ferramenta funciona por dentro.

```python
agent = AutonomousPlanningAgent(collection)
agent.plan()
```

**Limite de iterações.** O laço `while not done` não tem um número máximo de voltas. Se o modelo entrar em um ciclo, por exemplo chamando a mesma ferramenta indefinidamente, o programa não para. Um contador de segurança resolve:

```python
MAX_STEPS = 10
for step in range(MAX_STEPS):
    ...
else:
    raise RuntimeError("O agente excedeu o número máximo de passos")
```

### 4.5 Dia 5: Interface final com Gradio

O último notebook transforma o sistema em uma aplicação usável. O Gradio é construído em camadas, o que é um bom exemplo de desenvolvimento incremental.

**Primeira versão.** Um layout simples com título e descrição:

```python
with gr.Blocks(title="The Price is Right", fill_width=True) as ui:
    with gr.Row():
        gr.Markdown('<div style="text-align: center;font-size:24px">The Price is Right - Deal Hunting Agentic AI</div>')
ui.launch(inbrowser=True)
```

**Segunda versão.** Uma tabela, alimentada por um estado (`gr.State`) que guarda as oportunidades. O `gr.State` é o mecanismo que mantém dados entre interações sem usar variável global:

```python
opportunities = gr.State([initial_opportunity])
opportunities_dataframe = gr.Dataframe(
    headers=["Description", "Price", "Estimate", "Discount", "URL"],
    wrap=True,
    column_widths=[4, 1, 1, 1, 2],
    max_height=400,
)
ui.load(get_table, inputs=[opportunities], outputs=[opportunities_dataframe])
```

O notebook registra uma mudança importante: versões recentes do Gradio trocaram `height` por `max_height`. Esse tipo de detalhe é a razão pela qual é útil consultar a documentação da versão instalada.

**Terceira versão.** Interação: clicar em uma linha dispara um alerta.

```python
def do_select(opportunities, selected_index: gr.SelectData):
    row = selected_index.index[0]
    opportunity = opportunities[row]
    agent_framework.planner.messenger.alert(opportunity)

opportunities_dataframe.select(do_select, inputs=[opportunities], outputs=[])
```

O `gr.SelectData` entrega o índice da linha clicada. O manipulador usa esse índice para localizar a oportunidade no estado e envia o alerta pelo `MessagingAgent`.

**Execução do produto final.** O código principal fica em `price_is_right.py`, executado com:

```python
!uv run price_is_right.py
```

Antes disso, o notebook zera a memória do sistema com `DealAgentFramework.reset_memory()`, para que a demonstração comece com um conjunto conhecido de ofertas.

---

## 5. Boas Práticas, Armadilhas e Otimizações

### 5.1 Custo e latência

- **Escolha o modelo pelo papel.** `gpt-5-mini` com `reasoning_effort="minimal"` faz a triagem de ofertas, tarefa simples e de alto volume. `gpt-5.1` fica para o planejamento e a estimativa, onde o raciocínio vale mais.
- **Gerencie o cold start do Modal.** Para uso esporádico, aceite o atraso. Para demonstrações, use `scaledown_window` alto. Para produção com tráfego constante, avalie `MIN_CONTAINERS`.
- **Vetorize em lote.** O carregamento de 1.000 em 1.000 evita picos de memória e permite retomar em caso de erro.
- **Use embeddings locais quando os dados são sensíveis**, como o `all-MiniLM-L6-v2`, que roda na própria máquina.

### 5.2 Qualidade e robustez

- **Trate o zero como erro.** `get_price` devolve `0` quando não encontra número. Em um ensemble, um zero reduz artificialmente o preço estimado. Um valor ausente deve ser excluído da média, não tratado como preço.
- **Valide os preços das ofertas.** Ofertas "$XXX off" são uma fonte clássica de erro. A instrução no prompt ajuda, mas uma validação em código, comparando o preço com faixas plausíveis, é uma segunda barreira.
- **Prefira não responder a responder errado.** O prompt do `ScannerAgent` instrui o modelo a só responder com alta confiança. Esse princípio vale para qualquer sistema que vai gerar alertas para pessoas.
- **Pesos do ensemble precisam ser validados.** Os pesos 0,8 / 0,1 / 0,1 foram escolhidos e não otimizados no notebook. Qualquer ajuste deve usar o conjunto de validação, nunca o de teste.

### 5.3 Armadilhas observadas no material

- **Nomes de secret inconsistentes.** O Dia 1 pede `huggingface-secret`, mas os arquivos `pricer_service.py` e `pricer_service2.py` referenciam `hf-secret`. O notebook recomenda conferir na página de secrets do Modal, mas o erro só aparece no deploy.
- **Contagem de dados divergente.** O Dia 2 afirma que o Chroma terá 400 mil produtos, enquanto o texto geral fala em 800 mil e o código itera sobre todo o conjunto de treino. Documente qual foi realmente carregado.
- **Comentário desalinhado com o modelo.** No Dia 2, o comentário da função do RAG diz `gpt-5-mini`, mas o código chama `gpt-5.1`. Um leitor pode concluir que o experimento usou o modelo errado.
- **Laço sem limite.** O planejador não tem limite de passos. Um modelo que não converge pode gerar custos inesperados. Sempre inclua um teto.
- **Ferramentas resolvidas por `globals()`.** Como visto no Dia 4, isso permite que o modelo chame funções não previstas. Substitua por um dicionário de ferramentas autorizadas.
- **Requisição sem tratamento de erro.** A chamada ao Pushover não verifica status nem tempo limite. Uma falha silenciosa significa uma oferta boa que nunca chega ao usuário.
- **Múltiplas chamadas a `ui.launch`.** O notebook do Dia 5 chama `launch` em várias células. Cada chamada tenta abrir um servidor. Em um mesmo processo, feche a instância anterior ou use portas diferentes.
- **Ausência de visibilidade do que o agente fez.** O notebook imprime logs, mas um sistema de produção deveria registrar cada chamada de ferramenta, argumentos e resultado, para auditoria e depuração.

### 5.4 Segurança e engenharia

- **Credenciais em variáveis de ambiente.** Todas as chaves (OpenAI, Groq, Modal, Pushover, Hugging Face) vêm do `.env`. Nunca as coloque no código.
- **Princípio do menor privilégio para ferramentas.** Um agente deve ter acesso apenas às ferramentas que precisa. A ferramenta de notificação, por exemplo, não deveria poder ser chamada em loop.
- **Confirmação humana para ações de alto impacto.** O agente gera alertas, não compras. Se algum dia puder comprar, uma etapa de aprovação humana deve existir.
- **Isolamento do ambiente com `uv`.** Dependências fixas e ambiente reproduzível evitam que atualizações de biblioteca quebrem o sistema, como aconteceu com a mudança de `height` para `max_height` no Gradio.

---

## 6. Resumo Executivo e Checklist de Revisão

**Resumo.** O Capítulo 8 transforma o estimador de preços em um sistema agentic completo. O modelo ajustado do Capítulo 7 é publicado no Modal como serviço serverless. Um banco vetorial Chroma com embeddings de 384 dimensões fornece contexto por RAG ao modelo de fronteira. Três estimadores são combinados em um ensemble ponderado. Um agente planejador, guiado por chamadas de ferramentas, orquestra a busca de ofertas, a estimativa de valor e a notificação. A interface Gradio torna tudo acessível a uma pessoa. O aprendizado central é que **sistemas de IA confiáveis são compostos de muitas peças simples, cada uma testada isoladamente, com limites explícitos e falhas tratadas**. O modelo é uma peça, não o sistema inteiro.

### Checklist do Engenheiro

1. **Teste localmente antes de implantar.** Valide a lógica com `.local()` e só depois use `.remote()` ou `deploy`, para não gastar créditos com erros de código.
2. **Use RAG quando o conhecimento muda.** Adicionar produtos ao banco vetorial é barato. Retreinar um modelo a cada atualização não é.
3. **Limite o agente.** Defina número máximo de passos, lista explícita de ferramentas permitidas e descrições claras, incluindo restrições como "chame apenas uma vez".
4. **Trate falhas de cada componente.** Parsers devolvem valores ausentes, APIs podem falhar e o ensemble não deve misturar zeros com preços reais. Verifique o status de cada requisição externa.
5. **Valide pesos e métricas no conjunto de validação**, nunca no de teste, e documente cada escolha de combinação.
6. **Monitore custo, latência e decisões.** Registre cada chamada de ferramenta, o tempo de resposta do Modal e o gasto por execução, para saber o que o sistema realmente faz e quanto custa.