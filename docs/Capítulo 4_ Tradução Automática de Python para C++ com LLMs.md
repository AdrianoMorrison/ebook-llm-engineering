# Capítulo 4: Tradução Automática de Python para C++ com LLMs — Otimização de Código Guiada por Modelos de Fronteira

## 1. Visão Geral e Objetivo do Módulo

Python é produtivo, mas lento para cálculos numéricos intensivos. Reescrever um algoritmo em C++ costuma trazer ganhos de dezenas ou centenas de vezes, porém exige conhecimento de linguagem, de compilação e de otimização. Este módulo explora a pergunta: **um LLM de fronteira consegue fazer essa tradução sozinho, com desempenho competitivo?**

O projeto "Code Generator" resolve, na prática, os seguintes problemas de engenharia de IA:

- **Geração de código com restrição forte de saída:** o modelo precisa devolver apenas código C++ compilável, sem texto explicativo, porque a resposta será gravada diretamente em um arquivo e compilada.
- **Equivalência funcional:** a saída do C++ precisa ser idêntica à do Python. Velocidade sem correção não serve.
- **Avaliação comparativa de modelos:** o mesmo prompt é enviado a vários provedores (OpenAI, Anthropic, Google, xAI, Groq, OpenRouter e modelos locais via Ollama), e os resultados são medidos.
- **Interface para experimentação:** uma UI em Gradio permite colar o código Python, escolher o modelo e ver a conversão.
- **Ciclo de execução real:** a saída do modelo é compilada e executada, e o tempo medido, fechando o ciclo entre geração e validação.

## 2. Fundamentos Teóricos e Conceitos-Chave

### 2.1 Tradução de código como tarefa de geração condicionada

Um LLM gera texto token a token, condicionado ao contexto. Neste projeto, o contexto contém três coisas: um **system prompt** que define o papel ("converta Python em C++ de alta performance e responda somente com código"), um **user prompt** com o código-fonte e as informações da máquina, e a restrição do comando de compilação. O modelo, então, "traduz" o algoritmo da mesma forma que traduziria um texto de um idioma para outro, porém com a semântica de execução como alvo.

A analogia útil: é como pedir a um tradutor experiente que converta um poema e, além disso, reescreva-o para ser recitado no menor tempo possível, mantendo exatamente o mesmo conteúdo.

### 2.2 Restrições de formato como parte da engenharia

O código exige que a saída seja **apenas C++**. Por isso, o pipeline faz uma limpeza defensiva:

````python
reply = reply.replace('```cpp', '').replace('```', '')
````

Modelos costumam envelopar código em blocos Markdown, mesmo quando pedidos para não fazê-lo. Essa etapa de pós-processamento é a diferença entre um arquivo que compila e um arquivo com erro de sintaxe na primeira linha.

### 2.3 Equivalência funcional e benchmark

A referência do experimento é um cálculo numérico conhecido: a série de Leibniz para estimar π, com 200 milhões de iterações. O código Python usa `time.time()` para medir o tempo de execução, e a saída precisa ter exatamente o mesmo valor impresso com 12 casas decimais. Isso estabelece um critério duplo: **correção** (mesmo resultado) e **desempenho** (menor tempo).

### 2.4 Otimização pelo compilador

O comando de compilação usado é:

```
clang++ -std=c++17 -Ofast -mcpu=native -flto=thin -fvisibility=hidden -DNDEBUG main.cpp -o main
```

Cada flag tem um papel:

- `-std=c++17`: padrão da linguagem utilizado.
- `-Ofast`: nível máximo de otimização, que pode relaxar regras estritas de ponto flutuante (IEEE 754). Ganha velocidade, mas pode alterar resultados em casos extremos.
- `-mcpu=native`: gera instruções otimizadas para o processador da máquina onde o código roda.
- `-flto=thin`: *Link-Time Optimization*, que permite otimizar entre arquivos durante a ligação.
- `-fvisibility=hidden`: reduz símbolos exportados, o que ajuda na otimização e no tamanho do binário.
- `-DNDEBUG`: desativa `assert`, removendo verificações de depuração.

Por isso, o **prompt inclui as informações do sistema** (`retrieve_system_info`). Um modelo que sabe que a máquina tem determinada CPU e um determinado número de núcleos pode escolher paralelismo e instruções vetoriais adequados.

### 2.5 Modelos de raciocínio e esforço de inferência

Para modelos da OpenAI com capacidade de raciocínio, o código passa o parâmetro `reasoning_effort="high"`. Esse parâmetro controla quanto "pensamento" interno o modelo faz antes de responder. Em tarefas como otimização de código, mais raciocínio tende a produzir soluções melhores, ao custo de mais tokens e mais latência.

## 3. Stack Tecnológica e Bibliotecas

| Ferramenta | Papel no projeto |
| --- | --- |
| **`openai` (SDK Python)** | Cliente único usado para falar com vários provedores, já que muitos expõem uma API compatível com OpenAI. |
| **`python-dotenv` (`load_dotenv`)** | Carrega as chaves de API de um arquivo `.env`, evitando credenciais no código. |
| **`gradio`** | Cria a interface web com caixas de texto, dropdown de modelos e botão de conversão. |
| **`subprocess`** | Executa o compilador `clang++` e o binário gerado a partir do Python. |
| **`io` e `sys`** | Usados pela função `run_python`, que captura a saída de código Python executado via `exec`. |
| **`system_info` (módulo do curso)** | Retorna informações da máquina (CPU, sistema) para incluir no prompt. |
| **`clang++`** | Compilador C++ com otimizações avançadas (LTO, `-Ofast`). |
| **Provedores de modelo** | OpenAI (`gpt-5`), Anthropic (Claude Sonnet 4.5), xAI (Grok 4), Google (Gemini 2.5 Pro), Groq (`gpt-oss-120b`), OpenRouter (Qwen3 Coder 30B) e Ollama local (Qwen 2.5 Coder, DeepSeek Coder v2, `gpt-oss:20b`). |

Um padrão importante aparece aqui: a conexão a cada provedor é feita com a mesma classe `OpenAI`, mudando apenas `api_key` e `base_url`:

```python
anthropic = OpenAI(api_key=anthropic_api_key, base_url="https://api.anthropic.com/v1/")
ollama    = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
```

Isso reduz o código de integração a uma linha por provedor e facilita comparações justas, pois o restante do pipeline não muda.

## 4. Arquitetura e Passo a Passo da Implementação

### 4.1 Fluxo de dados

````
Código Python (entrada na UI)
   └─> messages_for(): monta system prompt + user prompt (com info da máquina e comando de compilação)
          └─> port(): envia ao modelo escolhido via cliente compatível com OpenAI
                 └─> limpeza: remove blocos ```cpp
                        └─> write_output(): grava main.cpp
                               └─> compile_and_run(): clang++ -> ./main (3 execuções)
                                      └─> tempo medido e comparado com o Python
````

A saída segue o padrão **entrada -> processamento -> saída**: o código Python entra, o modelo processa e devolve C++, e o C++ é validado pela compilação e pela execução.

### 4.2 Configuração das chaves e dos clientes

As chaves são lidas do ambiente com `load_dotenv`. O código imprime apenas os primeiros caracteres de cada chave para confirmar que ela foi carregada, sem expô-la por completo.

```python
load_dotenv(override=True)  # Lê o arquivo .env; override=True sobrescreve variáveis já existentes
openai_api_key = os.getenv('OPENAI_API_KEY')
```

Cada provedor recebe um cliente próprio. Modelos locais usam uma chave fictícia (`"ollama"`), pois o servidor local não exige autenticação.

### 4.3 Prompt: o núcleo da tarefa

O system prompt define o comportamento:

```python
system_prompt = """
Your task is to convert Python code into high performance C++ code.
Respond only with C++ code. Do not provide any explanation other than occasional comments.
The C++ response needs to produce an identical output in the fastest possible time.
"""
```

O user prompt injeta o código-fonte, as informações da máquina e o comando de compilação. Injetar o comando de compilação é uma decisão de engenharia importante: o modelo sabe exatamente como o código será construído e pode, por exemplo, usar recursos compatíveis com `-std=c++17`.

### 4.4 Função de conversão

````python
def port(model, python):
    client = clients[model]  # Escolhe o cliente do provedor correspondente
    openai_reasoning_models = {"gpt-5"}
    reasoning_effort = "high" if model in openai_reasoning_models else None

    response = client.chat.completions.create(
        model=model,
        messages=messages_for(python),
        reasoning_effort=reasoning_effort,
    )
    reply = response.choices[0].message.content
    reply = reply.replace('```cpp', '').replace('```', '')  # Remove o Markdown
    write_output(reply)  # Grava main.cpp para compilação
    return reply
````

Repare que `reasoning_effort=None` é aceito pela API, então o mesmo código serve a modelos com e sem esse parâmetro.

### 4.5 Compilação e medição

```python
def compile_and_run():
    try:
        # Compila main.cpp com as flags de otimização
        subprocess.run(compile_command, check=True, text=True, capture_output=True)
        # Executa o binário três vezes para observar variação de tempo
        for _ in range(3):
            print(subprocess.run(run_command, check=True, text=True, capture_output=True).stdout)
    except subprocess.CalledProcessError as e:
        print(f"An error occurred:\n{e.stderr}")
```

O `check=True` faz a função lançar exceção se o compilador ou o programa falhar, e a mensagem de erro do `stderr` é exibida. Executar três vezes ajuda a separar o tempo real de ruídos do sistema.

### 4.6 Interface Gradio

```python
with gr.Blocks() as ui:
    with gr.Row():
        python = gr.Textbox(label="Python code:", lines=28, value=pi)
        cpp = gr.Textbox(label="C++ code:", lines=28)
    with gr.Row():
        model = gr.Dropdown(models, label="Select model", value=models[0])
        convert = gr.Button("Convert code")
    convert.click(port, inputs=[model, python], outputs=[cpp])

ui.launch(inbrowser=True)
```

A interface é declarativa: o evento de clique liga a função `port` às caixas de entrada e saída.

### 4.7 Resultados reportados no notebook

O notebook registra as conversões de Ed Donner para o mesmo código. A tabela abaixo reproduz os valores do próprio arquivo, sem recalcular nada:

| Posição | Modelo | Resultado |
| --- | --- | --- |
| 1º | Gemini 2.5 Pro | 1440X de speedup |
| 2º | Grok 4 | 1060X |
| 3º | gpt-oss 20B | 238X |
| 4º | GPT-5 | 233X |
| 5º | Claude Sonnet 4.5 | 184X |
| 6º | Qwen3 Coder 30B | 168X |
| 7º | DeepSeek Coder v2 | 168X |
| 8º | OpenAI gpt-oss 120B | 14X |
| 9º | Qwen 2.5 Coder | Falhou |

Esses números dependem da máquina, da versão do compilador e de cada execução. Servem como referência comparativa, não como verdade absoluta.

## 5. Boas Práticas, Armadilhas e Otimizações

### Armadilhas encontradas no código

- **Modelo selecionável sem cliente:** o modelo `grok-4` aparece na lista `models`, mas não há entrada correspondente no dicionário `clients`. Escolhê-lo na UI gera `KeyError`. A correção é adicionar `"grok-4": grok` ao dicionário.
- **Flags específicas de plataforma:** `-mcpu=native` é válido no clang para ARM (por exemplo, Apple Silicon). Em processadores x86, a flag equivalente é `-march=native`. Se o código for rodado em outra arquitetura, a compilação falha.
- **Ponto flutuante com `-Ofast`:** a reordenação de operações pode alterar o resultado na última casa decimal. O critério de "saída idêntica" deve ser verificado de fato, não presumido.
- **Sobrescrita silenciosa:** `write_output` sempre sobrescreve `main.cpp`. Dois experimentos seguidos substituem o anterior sem backup.
- **Função `run_python` não usada:** ela executa código Python com `exec` e captura a saída. Como o próprio notebook não a chama, pode ser removida. Se for usada com código não confiável, `exec` representa risco de segurança, porque executa qualquer instrução com as mesmas permissões do processo.
- **Compilação e execução do código gerado por modelo:** o código C++ vem de um modelo externo e é compilado e executado localmente sem revisão. Em ambiente real, isso deve acontecer em sandbox ou container isolado.

### Custo e latência

- **Modelos de raciocínio são caros:** `reasoning_effort="high"` aumenta tokens e tempo de resposta. Para experimentos em lote, comece com esforço menor.
- **Execução repetida gera custo:** cada clique em "Convert code" é uma chamada paga nos provedores comerciais. Modelos locais via Ollama eliminam esse custo, mas dependem da GPU ou CPU da máquina.
- **Limite a escolha de modelos:** o próprio notebook lembra que só se deve selecionar os modelos que se pretende usar.

### Segurança de credenciais

- O código imprime os primeiros caracteres de cada chave para validação. Isso é aceitável para depuração local, mas é melhor remover a impressão antes de compartilhar o notebook.
- Mantenha as chaves no `.env` e adicione esse arquivo ao `.gitignore`.

### Boas práticas de engenharia

- **Valide a equivalência automaticamente:** compare a saída do Python e a do C++ em vez de confiar apenas no tempo medido.
- **Guarde as versões geradas:** salve cada `main.cpp` com um nome que identifique o modelo e a data, para comparar resultados depois.
- **Separe geração de validação:** o modelo gera, mas um teste automatizado decide se a conversão é aceitável.

## 6. Resumo Executivo e Checklist de Revisão

**Resumo:** este módulo mostra que um LLM pode atuar como otimizador de código quando recebe um objetivo claro, restrições de formato e informações do ambiente de execução. O pipeline é simples (prompt, geração, limpeza, compilação, execução), mas o valor está nas decisões ao redor: exigir saída apenas em C++, injetar o comando de compilação e as características da máquina, medir o tempo de forma repetida e comparar vários provedores com a mesma interface. Os resultados mostram diferenças grandes entre modelos, e a ordem de desempenho não deve ser tomada como permanente, pois depende da máquina, da versão dos modelos e do compilador.

**Checklist do Engenheiro:**

- [ ] Verifiquei que todo modelo listado no dropdown tem um cliente correspondente (corrigir o `grok-4`).
- [ ] Ajustei as flags do compilador à arquitetura da minha máquina (`-mcpu=native` no ARM, `-march=native` no x86).
- [ ] Validei que a saída do C++ é idêntica à do Python, não apenas mais rápida.
- [ ] Executei o binário gerado em ambiente isolado, pois o código veio de um modelo não revisado.
- [ ] Guardei as chaves de API no `.env` e as mantive fora do controle de versão.
- [ ] Registrei custo e tempo de cada modelo antes de comparar resultados.