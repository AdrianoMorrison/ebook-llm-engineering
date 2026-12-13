# Capítulo 5: RAG na Prática — Do Recuperador Simples ao Pipeline Avaliado com LangChain e Chroma

## 1. Visão Geral e Objetivo do Módulo

Um LLM sozinho responde com base no que aprendeu durante o treinamento. Ele não conhece os contratos, produtos e funcionários de uma empresa específica e, pior, pode inventar respostas com aparência convincente quando não sabe. **RAG (Retrieval-Augmented Generation)** resolve esse problema de forma barata e rápida: antes de responder, o sistema busca trechos relevantes em uma base de conhecimento própria e os entrega ao modelo como contexto.

O módulo acompanha a construção de um assistente para a **Insurellm**, uma empresa fictícia de tecnologia para seguros, com dois requisitos explícitos do enunciado: **alta precisão** e **baixo custo**. Os problemas de engenharia abordados são:

- **Recuperação de informação:** como encontrar o trecho certo entre centenas de documentos.
- **Segmentação de documentos:** como dividir textos longos sem perder o sentido.
- **Representação vetorial:** como transformar texto em números que capturam significado.
- **Orquestração:** como montar o fluxo recuperar -> montar prompt -> gerar resposta.
- **Avaliação:** como medir se o sistema realmente acerta, em vez de confiar na impressão de quem testou.

O notebook do Day 5 não estava disponível no material enviado, por isso este capítulo cobre os Days 1 a 4.

## 2. Fundamentos Teóricos e Conceitos-Chave

### 2.1 Por que RAG e não treinar um modelo novo

Ajustar um modelo (fine-tuning) para conhecer documentos internos é caro, demorado e difícil de atualizar. RAG separa conhecimento de raciocínio: o modelo fornece a linguagem e a capacidade de síntese, e a base de dados fornece os fatos. Quando um contrato muda, basta reindexar o documento. Essa separação é a principal razão de RAG ser apontado, no próprio material, como a técnica mais aplicável no curso.

### 2.2 Abordagem ingênua: busca por palavras-chave

O Day 1 começa com a versão mais simples possível. Cada arquivo de funcionário ou produto é lido para um dicionário, usando o nome como chave. A função `get_relevant_context` limpa a pergunta, separa as palavras e devolve os documentos cujo nome aparece no texto:

```python
def get_relevant_context(message):
    # Mantém apenas letras e espaços, remove pontuação
    text = ''.join(ch for ch in message if ch.isalpha() or ch.isspace())
    words = text.lower().split()
    # Devolve o conteúdo de cada palavra que for chave no dicionário
    return [knowledge[word] for word in words if word in knowledge]
```

Funciona para perguntas como "Who is Lancaster?", mas falha em qualquer pergunta que não use exatamente o nome do arquivo. Uma pergunta sobre "seguro de vida" não recupera nada, mesmo que existam documentos sobre o assunto. É o motivo pelo qual o próprio curso chama essa abordagem de "brute-force" e a substitui nas aulas seguintes.

### 2.3 Chunking: dividir para recuperar melhor

Um documento inteiro é grande demais para caber no contexto com eficiência e, além disso, mistura assuntos. **Chunking** divide o texto em pedaços menores. O Day 2 usa o `RecursiveCharacterTextSplitter` com:

- `chunk_size=1000`: tamanho máximo de cada pedaço, em caracteres.
- `chunk_overlap=200`: trecho repetido entre pedaços vizinhos.

A sobreposição existe para que uma frase partida entre dois chunks ainda apareça por inteiro em pelo menos um deles. O divisor é "recursivo" porque tenta quebrar primeiro em parágrafos, depois em linhas e só então em palavras, preservando ao máximo a estrutura natural do texto.

Há um trade-off claro: chunks pequenos são precisos, mas podem perder contexto; chunks grandes carregam contexto, mas diluem a relevância na busca.

### 2.4 Embeddings: significado como vetor

Um **embedding** é um vetor de números que representa o significado de um texto. Textos com significados parecidos ficam próximos no espaço vetorial, mesmo sem palavras em comum. Por isso, "seguro de carro" e "cobertura automotiva" podem ser recuperados juntos, algo que a busca por palavras-chave do Day 1 não faz.

O Day 2 usa o modelo `all-MiniLM-L6-v2`, da biblioteca `sentence-transformers`, que gera vetores de **384 dimensões** e roda localmente, sem custo por chamada. O notebook também deixa a opção comentada do `text-embedding-3-large` da OpenAI, que costuma ser mais preciso, porém pago. Essa escolha é a típica decisão de custo versus qualidade do projeto.

### 2.5 Vector store: o banco de vetores

**Chroma** armazena os chunks, seus vetores e metadados, e executa a busca por similaridade. O Day 2 adiciona um campo `doc_type` a cada documento, derivado do nome da pasta (`products`, `employees`, `contracts`, `company`). Esse metadado permite filtrar buscas e também colorir a visualização posterior.

### 2.6 Visualizando vetores com t-SNE

Vetores têm centenas de dimensões, o que humanos não conseguem enxergar. **t-SNE** reduz essas dimensões para 2 ou 3, preservando a vizinhança relativa dos pontos. O objetivo não é medir distâncias exatas, e sim verificar se documentos do mesmo tipo tendem a se agrupar. Se os pontos de um tipo aparecem misturados com os de outro, isso sugere que a base precisa de melhor segmentação ou de metadados mais claros.

### 2.7 Temperatura e geração controlada

No Day 3, o modelo é criado com `temperature=0`. A temperatura controla a escolha de tokens durante a geração: em 0, o modelo sempre escolhe o token mais provável, o que torna as respostas mais previsíveis. O notebook faz uma ressalva importante: temperatura 0 não garante reprodutibilidade total. Também é necessário fixar a semente aleatória, e mesmo assim nem sempre há reprodutibilidade. Para criatividade, o caminho recomendado é ajustar o system prompt.

## 3. Stack Tecnológica e Bibliotecas

| Ferramenta | Papel no módulo |
| --- | --- |
| **LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`)** | Orquestração: loaders de documentos, divisores de texto e objetos padronizados como `retriever` e `llm`, todos com o método `invoke()`. |
| **`langchain-openai` (`ChatOpenAI`, `OpenAIEmbeddings`)** | Integração com os modelos da OpenAI. O `gpt-4.1-nano` é usado como LLM principal por ser barato. |
| **`langchain-huggingface` (`HuggingFaceEmbeddings`)** | Gera embeddings localmente com `all-MiniLM-L6-v2`. |
| **`langchain-chroma` (`Chroma`)** | Banco de vetores persistido em disco na pasta `vector_db`. |
| **`tiktoken`** | Conta tokens do corpus no formato do modelo, para estimar custo antes de enviar qualquer coisa. |
| **`scikit-learn` (`TSNE`)** | Redução de dimensionalidade para visualização. |
| **`plotly`** | Gráficos 2D e 3D interativos dos vetores. |
| **`gradio` (`ChatInterface`)** | Interface de chat para testar o assistente. |
| **`python-dotenv`** | Carregamento das chaves de API a partir de `.env`. |

> **Nota de versão:** o Day 3 usa a API do LangChain 1.0. Os imports mudaram em relação a versões antigas, por exemplo `langchain_chroma` e `langchain_text_splitters` são pacotes separados. Código de tutoriais antigos pode falhar por esse motivo.

## 4. Arquitetura e Passo a Passo da Implementação

### 4.1 Fluxo geral

```
Indexação (Days 2 e 3)
  knowledge-base/*.md
    └─> DirectoryLoader (metadado doc_type)
          └─> RecursiveCharacterTextSplitter (1000 caracteres, 200 de sobreposição)
                └─> HuggingFaceEmbeddings (all-MiniLM-L6-v2, 384 dimensões)
                      └─> Chroma (vector_db, persistido em disco)

Consulta (Day 3)
  pergunta
    └─> retriever.invoke() (busca os chunks mais similares, k=4 por padrão)
          └─> monta SystemPrompt com o contexto
                └─> ChatOpenAI (gpt-4.1-nano, temperature=0)
                      └─> resposta
```

### 4.2 Indexação: carregar e dividir

O Day 2 primeiro mede o corpus para estimar custo. Ele conta caracteres e tokens com `tiktoken`, o que permite saber quanto um modelo cobraria por cada documento antes de qualquer chamada.

Depois, carrega os arquivos com `DirectoryLoader`, adicionando o tipo do documento como metadado:

```python
folders = glob.glob("knowledge-base/*")
documents = []
for folder in folders:
    doc_type = os.path.basename(folder)  # Ex.: "products", "employees"
    loader = DirectoryLoader(folder, glob="**/*.md", loader_cls=TextLoader,
                             loader_kwargs={'encoding': 'utf-8'})
    for doc in loader.load():
        doc.metadata["doc_type"] = doc_type  # Metadado usado em filtros e gráficos
        documents.append(doc)
```

Em seguida, divide em chunks:

```python
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)
```

### 4.3 Indexação: vetorizar e persistir

```python
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Se já existe uma base anterior, apaga a coleção para evitar duplicatas
if os.path.exists(db_name):
    Chroma(persist_directory=db_name, embedding_function=embeddings).delete_collection()

# Gera os vetores de todos os chunks e grava no disco
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings,
                                    persist_directory=db_name)
```

A remoção prévia da coleção é uma decisão de engenharia importante: sem ela, rodar o notebook duas vezes duplicaria cada chunk e distorceria a busca.

### 4.4 Consulta: o pipeline RAG completo (Day 3)

O Day 3 reconecta à base já persistida, sem reindexar, e cria os dois objetos centrais do LangChain:

```python
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")  # Mesmo modelo da indexação!
vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)

retriever = vectorstore.as_retriever()                    # Busca por similaridade
llm = ChatOpenAI(temperature=0, model_name=MODEL)         # Geração determinística
```

A regra mais crítica desta etapa é usar **o mesmo modelo de embeddings na indexação e na consulta**. Vetores gerados por modelos diferentes vivem em espaços incompatíveis, e a busca retorna resultados sem sentido, sem nenhum erro explícito.

A função que une tudo:

```python
SYSTEM_PROMPT_TEMPLATE = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
If relevant, use the given context to answer any question.
If you don't know the answer, say so.
Context:
{context}
"""

def answer_question(question: str, history):
    docs = retriever.invoke(question)                          # 1. Recupera os trechos
    context = "\n\n".join(doc.page_content for doc in docs)    # 2. Junta o texto
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)  # 3. Injeta no prompt
    response = llm.invoke([SystemMessage(content=system_prompt),
                           HumanMessage(content=question)])    # 4. Gera a resposta
    return response.content
```

A instrução "If you don't know the answer, say so" é a principal defesa contra alucinação, mas ela depende de o contexto recuperado conter a resposta. Por isso a qualidade da recuperação limita a qualidade da resposta.

A interface fecha o ciclo:

```python
gr.ChatInterface(answer_question).launch()
```

O próprio notebook demonstra o problema que RAG resolve: perguntar "Who is Avery?" diretamente ao LLM, sem contexto, produz uma resposta sem base nos documentos da empresa.

### 4.5 Avaliação de retrieval e de resposta (Day 4)

O Day 4 trata a avaliação como parte do produto, não como detalhe. O módulo `evaluation` carrega **150 perguntas de teste**, cada uma com categoria, resposta de referência e palavras-chave esperadas. A distribuição é:

| Categoria | Quantidade |
| --- | --- |
| direct_fact | 70 |
| temporal | 20 |
| spanning | 20 |
| comparative | 10 |
| numerical | 10 |
| relationship | 10 |
| holistic | 10 |

A avaliação tem duas camadas.

**Camada 1: qualidade da recuperação**, com `evaluate_retrieval`:

- **MRR (Mean Reciprocal Rank):** mede em que posição aparece o primeiro documento relevante. Se ele aparece em primeiro, a métrica é 1; em segundo, 0,5; e assim por diante. O exemplo do notebook tem MRR de 0,1667, o que indica que o documento correto só apareceu por volta da sexta posição.
- **nDCG:** avalia a qualidade do ranking inteiro, dando mais peso a relevantes no topo.
- **Keyword coverage:** percentual de palavras-chave esperadas presentes nos chunks recuperados. No exemplo, 2 de 3 palavras foram encontradas, ou 66,7%.

**Camada 2: qualidade da resposta**, com `evaluate_answer`, que usa um LLM como juiz. Ele atribui notas de **accuracy**, **completeness** e **relevance** e escreve um feedback textual. No exemplo, a resposta recebeu 5 em precisão e relevância e 4 em completude, porque omitiu o sobrenome presente na referência.

Essa separação é decisiva para diagnóstico. Se o MRR é baixo e a resposta é ruim, o problema está na recuperação. Se a recuperação é boa e a resposta falha, o problema está no prompt ou no modelo de geração.

## 5. Boas Práticas, Armadilhas e Otimizações

### Recuperação

- **Verifique a busca antes de culpar o modelo.** Teste `retriever.invoke()` isoladamente, como o próprio Day 3 faz. Se o chunk certo não aparece, nenhum prompt salva a resposta.
- **Ajuste chunk_size e overlap com testes.** Os valores 1000 e 200 são um ponto de partida, não uma regra. A avaliação do Day 4 é a forma correta de comparar configurações.
- **Considere k e filtros por metadado.** O retriever padrão devolve poucos resultados e não filtra por tipo. Usar o `doc_type` para restringir a busca pode melhorar a precisão em perguntas sobre produtos ou funcionários.

### Armadilhas encontradas nos notebooks

- **Perguntas de acompanhamento se perdem:** a função `answer_question` recebe `history` mas não o utiliza. A busca usa apenas a pergunta atual, então "E o prazo dele?" não recupera nada útil. Em uma versão de produção, a pergunta deve ser reescrita com base no histórico antes da busca.
- **Embeddings incompatíveis:** trocar o modelo de embeddings sem reindexar a base corrompe a busca silenciosamente.
- **Chunks duplicados:** rodar a indexação sem apagar a coleção anterior duplica os vetores.
- **Mistura de modelo de embedding no Day 2:** a linha do `OpenAIEmbeddings` está comentada. Se for ativada sem reindexar, o mesmo problema da incompatibilidade ocorre.

### Custo e privacidade

- **Meça antes de gerar.** O `tiktoken` do Day 2 mostra o tamanho do corpus. Isso permite estimar o custo de indexação quando se usa embeddings pagos.
- **Embeddings locais reduzem custo recorrente.** O `all-MiniLM-L6-v2` roda sem cobrança por chamada, o que justifica a escolha para uma empresa que prioriza custo baixo.
- **Dados internos e provedores externos:** cada pergunta e cada chunk recuperado são enviados ao modelo da OpenAI. Verifique se esse fluxo atende às políticas de dados da empresa.

### Avaliação

- **Use LLM-as-judge com cautela.** As notas do juiz são úteis para comparar versões, mas o próprio juiz pode errar. Complemente com revisão humana nas categorias mais importantes.
- **Olhe por categoria.** Uma média alta pode esconder falhas em perguntas `temporal` ou `comparative`, que são mais difíceis.

## 6. Resumo Executivo e Checklist de Revisão

**Resumo:** RAG transforma um LLM genérico em um assistente que responde com base em documentos próprios. O pipeline se divide em duas fases: indexação, que carrega, divide, vetoriza e persiste os documentos; e consulta, que recupera os trechos mais relevantes e os entrega ao modelo com instruções claras. O resultado depende mais da qualidade da recuperação do que da sofisticação do modelo de geração, e por isso a avaliação separada de retrieval e de resposta é o aprendizado central deste módulo. Sem medir, não há como saber se o assistente de fato acerta.

**Checklist do Engenheiro:**

- [ ] Estimei o tamanho do corpus em tokens com `tiktoken` antes de indexar.
- [ ] Usei o mesmo modelo de embeddings na indexação e na consulta.
- [ ] Testei `retriever.invoke()` isoladamente para confirmar que o chunk correto é recuperado.
- [ ] Apaguei ou recriei a coleção ao reindexar, evitando duplicatas.
- [ ] Avaliei retrieval (MRR, nDCG, keyword coverage) e resposta (accuracy, completeness, relevance) separadamente.
- [ ] Analisei os resultados por categoria, não apenas pela média, e tratei o histórico de conversa antes de confiar em perguntas de acompanhamento.