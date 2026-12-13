# Capítulo 2: Provedores, Interfaces e Ferramentas — De Chamadas de API a Assistentes Multimodais

## 1. Visão Geral e Objetivo do Módulo

Na Semana 1 você aprendeu a conversar com um LLM por código e a entender que cada chamada é independente. A Semana 2 responde à pergunta seguinte: **como construir produtos reais em cima desses modelos?** Isso envolve quatro desafios de engenharia que o módulo aborda:

1. **Escolher e trocar de modelo.** Existem dezenas de provedores (OpenAI, Anthropic, Google, DeepSeek, Groq, xAI, modelos locais). Cada um tem preço, velocidade e capacidades diferentes. O módulo mostra como acessá-los com um único padrão de código.
2. **Controlar o esforço de raciocínio.** Modelos modernos aceitam um parâmetro que define quanto "pensam" antes de responder. Isso troca custo e latência por qualidade.
3. **Criar interfaces para humanos.** Um script no terminal não serve a usuários. O módulo usa o **Gradio** para transformar funções Python em interfaces web, com streaming de texto, seleção de modelo e autenticação.
4. **Dar capacidades ao modelo além de texto.** Com *tools* (ou *function calling*), o LLM pode pedir que o seu código execute uma função, como consultar um banco de dados. Com geração de imagem e áudio, ele passa a ser multimodal.

Os projetos seguem uma progressão. Começa-se com um *chat* simples em Gradio, passa-se para um assistente de companhia aérea com ferramentas e banco de dados e termina-se com um assistente que responde em texto, em áudio e com imagens. Essa progressão é o esqueleto de muitos produtos reais de atendimento ao cliente.

## 2. Fundamentos Teóricos e Conceitos-Chave

### 2.1 Um padrão, muitos provedores

A API de *Chat Completions* da OpenAI virou padrão de fato. Google (Gemini), DeepSeek, Groq, xAI (Grok), OpenRouter e Ollama expõem endpoints compatíveis. A consequência prática é que **um único cliente Python atende a todos**, bastando trocar `base_url` e `api_key`:

```python
from openai import OpenAI
import os

openai    = OpenAI()  # usa OPENAI_API_KEY do ambiente
gemini    = OpenAI(api_key=os.getenv("GOOGLE_API_KEY"),
                   base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
deepseek  = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"),
                   base_url="https://api.deepseek.com")
ollama    = OpenAI(api_key="ollama",
                   base_url="http://localhost:11434/v1")  # modelo local, sem custo

# O mesmo formato de mensagens funciona em todos
mensagens = [{"role": "user", "content": "Conte uma piada sobre engenharia de IA"}]
resposta = gemini.chat.completions.create(model="gemini-2.5-pro", messages=mensagens)
```

Nem todo provedor, porém, oferece endpoint compatível. A Anthropic, por exemplo, tem uma biblioteca própria (`anthropic`) com formato diferente. O módulo mostra que é possível usar o cliente OpenAI também para a Anthropic, mas com ressalvas de compatibilidade. Para recursos específicos, como cache de prompt explícito, a biblioteca nativa costuma ser a melhor escolha.

### 2.2 Routers e camadas de abstração

Gerenciar uma chave por provedor fica cansativo. O módulo apresenta três alternativas:

- **OpenRouter:** um roteador que dá acesso a centenas de modelos com uma única chave e um único endpoint no formato OpenAI. Ideal para comparar modelos.
- **LangChain:** um framework amplo, com abstrações para cadeias, agentes e memória. Poderoso, porém pesado. Aparece no módulo como `ChatOpenAI(model="gpt-5-mini")`.
- **LiteLLM:** uma biblioteca leve que expõe uma única função `completion()` para dezenas de provedores, com contabilidade de tokens e custo embutida. É a preferida do autor do curso.

```python
from litellm import completion

resposta = completion(model="openai/gpt-4.1", messages=mensagens)
print(resposta.usage.total_tokens)
print(resposta._hidden_params["response_cost"])  # custo estimado da chamada
```

Vale notar o trade-off. Um roteador ou framework acelera o desenvolvimento, mas adiciona uma dependência e uma camada extra de depuração. Para protótipos, a abstração compensa. Para produtos com requisitos rígidos, é preciso avaliar caso a caso.

### 2.3 Inferência com mais raciocínio: *reasoning effort*

Uma das lições mais interessantes do módulo é que **o mesmo modelo pode responder com qualidade diferente conforme o tempo de raciocínio que recebe**. Os modelos da família GPT-5 aceitam `reasoning_effort` com valores como `minimal`, `low`, `medium` e `high`:

```python
pergunta = [{"role": "user", "content":
    "Você lança 2 moedas. Uma delas é cara. Qual a probabilidade de a outra ser coroa? "
    "Responda apenas com a probabilidade."}]

# Pouco raciocínio: rápido e barato
openai.chat.completions.create(model="gpt-5-nano", messages=pergunta, reasoning_effort="minimal")

# Mais raciocínio: mais lento e mais caro, mas melhor em problemas difíceis
openai.chat.completions.create(model="gpt-5-nano", messages=pergunta, reasoning_effort="low")
```

Esse conceito se chama **inference-time scaling**: em vez de treinar um modelo maior, você gasta mais computação na hora da resposta. Na prática, o raciocínio gerado também conta como tokens de saída e, portanto, como custo. O módulo compara modelos em um quebra-cabeça de vermes roendo livros (um problema que exige pensar na espessura das capas e na ordem das páginas) e em um dilema do prisioneiro, para mostrar como cada provedor responde a problemas que testam raciocínio e estratégia.

### 2.4 Cache de prompt

Quando o mesmo contexto longo é enviado repetidamente, pagar por ele toda vez é desperdício. O módulo demonstra isso com o texto integral de *Hamlet* (cerca de 32 mil palavras) incluído em uma pergunta:

```python
with open("hamlet.txt", "r", encoding="utf-8") as f:
    hamlet = f.read()

pergunta[0]["content"] += "\n\nContexto completo da peça:\n\n" + hamlet
resposta = completion(model="gemini/gemini-3.1-flash-lite", messages=pergunta)

print(resposta.usage.prompt_tokens_details.cached_tokens)  # tokens reaproveitados do cache
```

A ideia central é o **prefixo**. O cache só funciona quando o início do prompt é idêntico entre chamadas. Por isso a documentação da OpenAI recomenda colocar instruções e exemplos fixos no começo, e os dados variáveis do usuário no fim. Cada provedor tem regras próprias:

| Provedor | Como funciona | Custo |
| --- | --- | --- |
| OpenAI | Automático, por prefixo exato | Entrada em cache custa cerca de 4x menos |
| Anthropic | Explícito: você marca o que cachear | Primeira gravação custa 25% mais; leituras custam cerca de 10x menos |
| Google Gemini | Implícito e explícito | Varia conforme o modo |

Regra de engenharia: **organize o prompt do mais estável para o mais variável.** Uma inversão dessa ordem pode eliminar o benefício do cache sem que você perceba.

### 2.5 Conversas entre modelos: o histórico como lista

O módulo fecha a parte de texto com um experimento: um modelo "argumentativo" (GPT-4.1-mini) conversando com um modelo "educado" (Claude Haiku). A lição não é o humor, e sim a estrutura. Uma conversa é uma lista alternada de mensagens `user` e `assistant`, e **cada modelo precisa enxergar o próprio papel como `assistant`** para manter a coerência:

```python
def call_claude():
    messages = [{"role": "system", "content": claude_system}]
    for gpt, claude_message in zip(gpt_messages, claude_messages):
        messages.append({"role": "user", "content": gpt})          # o que o GPT disse
        messages.append({"role": "assistant", "content": claude_message})  # o que o Claude disse
    messages.append({"role": "user", "content": gpt_messages[-1]})
    response = anthropic.chat.completions.create(model=claude_model, messages=messages)
    return response.choices[0].message.content
```

Um detalhe importante: a função `call_claude` precisa inverter os papéis em relação a `call_gpt`. Se você esquecer disso, o modelo passa a responder a si mesmo. Para três ou mais participantes, o módulo sugere uma técnica mais robusta: um único prompt de sistema com a descrição de todos os personagens e um único prompt de usuário com o histórico completo em texto.

### 2.6 Gradio: de função Python a interface web

O Gradio cria uma interface web a partir de uma função Python. O módulo apresenta três níveis de abstração:

- **`gr.Interface`**: para casos simples, com entradas e saídas bem definidas.
- **`gr.ChatInterface`**: para chatbots. Recebe `fn(message, history)`.
- **`gr.Blocks`**: para interfaces personalizadas, com layout e eventos controlados.

Por baixo dos panos, o Gradio gera um frontend em Svelte, sobe um servidor baseado em Starlette e cria rotas de backend para cada função. Entender isso ajuda a depurar: quando algo falha, o erro quase sempre está no seu callback Python, não na interface.

O **streaming** é feito com um gerador. Basta usar `yield` em vez de `return`:

```python
def stream_gpt(prompt):
    stream = openai.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "system", "content": system_message},
                  {"role": "user", "content": prompt}],
        stream=True                          # recebe a resposta em pedaços
    )
    resultado = ""
    for chunk in stream:
        resultado += chunk.choices[0].delta.content or ""  # alguns pedaços vêm vazios
        yield resultado                       # o Gradio atualiza a tela a cada yield
```

## 3. Stack Tecnológica e Bibliotecas

| Ferramenta | Papel no projeto |
| --- | --- |
| `openai` | Cliente universal para qualquer provedor compatível com Chat Completions. |
| `anthropic` | Biblioteca nativa da Anthropic, usada para Claude e para cache explícito. |
| `google-genai` | Biblioteca nativa do Gemini, mostrada como alternativa ao cliente compatível. |
| `litellm` | Função `completion()` unificada, com contagem de tokens e custo por chamada. |
| `langchain-openai` | Camada de abstração do LangChain, apresentada como alternativa mais pesada. |
| OpenRouter | Roteador que dá acesso a centenas de modelos com uma chave. |
| Ollama | Runtime local para `llama3.2` e `gpt-oss:20b` (este último exige cerca de 16 GB de RAM). |
| `gradio` | Criação de interfaces web: `Interface`, `ChatInterface`, `Blocks`, streaming e autenticação. |
| `tiktoken`, `requests` | Contagem de tokens e chamadas HTTP diretas, para entender o que as bibliotecas fazem por baixo. |
| `sqlite3` | Banco de dados embutido em Python, usado para guardar preços de passagens. |
| `PIL` (Pillow) | Converte a imagem retornada em base64 para um objeto que o Gradio exibe. |
| `gpt-image-1-mini` | Geração de imagens. Custa cerca de 3 centavos por imagem, segundo o notebook. |
| `gpt-4o-mini-tts` | Síntese de voz (texto para áudio), com vozes como `onyx`, `alloy` e `coral`. |
| `scraper` (auxiliar) | Extração de conteúdo de páginas web, reaproveitada da Semana 1. |

## 4. Arquitetura e Passo a Passo da Implementação

O módulo evolui em três projetos. Acompanhe a arquitetura de cada um.

### 4.1 Projeto 1: Chatbot com personalidade por prompt (Day 3)

O fluxo é: a interface envia `(mensagem, histórico)` para `chat()`, que monta a lista completa de mensagens e devolve a resposta.

```python
system_message = "You are a helpful assistant in a clothes store..."  # persona e regras de negócio

def chat(message, history):
    history = [{"role": h["role"], "content": h["content"]} for h in history]  # limpa campos extras
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
    stream = openai.chat.completions.create(model=MODEL, messages=messages, stream=True)
    response = ""
    for chunk in stream:
        response += chunk.choices[0].delta.content or ""
        yield response

gr.ChatInterface(fn=chat, type="messages").launch()
```

O notebook mostra uma técnica simples e poderosa: **injetar regras de negócio pelo prompt de sistema**. A loja oferece descontos em chapéus e sugere esses itens. Quando o cliente menciona "cinto", um `if` acrescenta uma instrução extra ao prompt. É uma forma de *roteamento leve*, em que o código decide qual contexto adicional enviar com base na mensagem.

O parâmetro `type="messages"` faz o Gradio usar o formato de lista de dicionários, o mesmo que a API espera. Isso elimina uma conversão manual.

### 4.2 Projeto 2: Assistente de companhia aérea com *tools* (Day 4)

Este é o núcleo técnico do módulo. Uma **tool** é uma descrição estruturada de uma função Python. O LLM não executa o código; ele **pede** que você o execute, e você devolve o resultado.

**Passo 1: definir a função e sua descrição.**

```python
def get_ticket_price(destination_city):
    price = ticket_prices.get(destination_city.lower(), "Unknown ticket price")
    return f"The price of a ticket to {destination_city} is {price}"

price_function = {
    "name": "get_ticket_price",
    "description": "Get the price of a return ticket to the destination city.",
    "parameters": {
        "type": "object",
        "properties": {
            "destination_city": {"type": "string",
                                 "description": "The city that the customer wants to travel to"},
        },
        "required": ["destination_city"],
        "additionalProperties": False
    }
}
tools = [{"type": "function", "function": price_function}]
```

A descrição é tão importante quanto o código. É ela que o modelo lê para decidir *quando* chamar a função e *quais argumentos* passar. Descrições vagas causam chamadas erradas.

**Passo 2: deixar o modelo decidir.** Quando `finish_reason` é `"tool_calls"`, o modelo não respondeu ainda; ele pediu uma ação.

```python
def chat(message, history):
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
    response = openai.chat.completions.create(model=MODEL, messages=messages, tools=tools)

    while response.choices[0].finish_reason == "tool_calls":
        mensagem_do_modelo = response.choices[0].message
        respostas_das_tools = handle_tool_calls(mensagem_do_modelo)
        messages.append(mensagem_do_modelo)     # registra o pedido do modelo
        messages.extend(respostas_das_tools)    # registra o resultado da execução
        response = openai.chat.completions.create(model=MODEL, messages=messages, tools=tools)

    return response.choices[0].message.content
```

O laço `while` é a evolução importante. Ele permite que o modelo encadeie várias chamadas, como consultar duas cidades em sequência, antes de responder. Sem ele, o assistente só responderia com uma rodada de ferramentas.

**Passo 3: executar as ferramentas pedidas.** Os argumentos chegam como string JSON e precisam de `json.loads`. Cada resultado deve voltar com o `tool_call_id` correspondente, para que o modelo saiba a qual pedido aquela resposta pertence.

```python
def handle_tool_calls(message):
    responses = []
    for tool_call in message.tool_calls:          # pode haver várias chamadas numa mesma resposta
        if tool_call.function.name == "get_ticket_price":
            arguments = json.loads(tool_call.function.arguments)
            city = arguments.get("destination_city")
            price_details = get_ticket_price(city)
            responses.append({
                "role": "tool",
                "content": price_details,
                "tool_call_id": tool_call.id      # vincula resposta ao pedido
            })
    return responses
```

### 4.3 Projeto 2 (continuação): persistência com SQLite

Os preços saem de um dicionário e passam a vir de um banco SQLite. A consulta usa parâmetros `?`, o que protege contra injeção de SQL:

```python
def get_ticket_price(city):
    with sqlite3.connect(DB) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT price FROM prices WHERE city = ?", (city.lower(),))  # ? = parâmetro seguro
        result = cursor.fetchone()
        return f"Ticket price to {city} is ${result[0]}" if result else "No price data available for this city"
```

A escrita usa `INSERT ... ON CONFLICT DO UPDATE` (conhecido como *upsert*), que insere ou atualiza conforme a cidade já exista. Isso torna a rotina de carga idempotente: rodá-la duas vezes não duplica registros.

### 4.4 Projeto 3: assistente multimodal (Day 5)

O último projeto combina tudo. Um clique no chat aciona um pipeline com quatro saídas: texto, áudio, imagem e a interface:

```
Mensagem do usuário
   │
   ▼
chat(history)  ──► LLM decide se usa ferramentas (get_ticket_price no SQLite)
   │
   ├──► texto da resposta
   ├──► talker(texto)  → áudio (gpt-4o-mini-tts)
   └──► artist(cidade) → imagem (gpt-image-1-mini), se uma cidade foi consultada
```

A função de imagem converte o resultado em base64 para um objeto que o Pillow entende:

```python
def artist(city):
    image_response = openai.images.generate(
        model="gpt-image-1-mini",
        prompt=f"An image representing a vacation in {city}, ... vibrant pop-art style",
        size="1024x1024", n=1
    )
    image_data = base64.b64decode(image_response.data[0].b64_json)
    return Image.open(BytesIO(image_data))
```

A interface usa `gr.Blocks`, o nível mais controlado do Gradio. Aqui o evento de envio é encadeado em duas etapas com `.then()`: primeiro a mensagem do usuário entra no chat, depois o modelo responde.

```python
with gr.Blocks() as ui:
    with gr.Row():
        chatbot = gr.Chatbot(height=500, type="messages")
        image_output = gr.Image(height=500, interactive=False)
    with gr.Row():
        audio_output = gr.Audio(autoplay=True)
    with gr.Row():
        message = gr.Textbox(label="Chat with our AI Assistant:")

    message.submit(put_message_in_chatbot, inputs=[message, chatbot], outputs=[message, chatbot]).then(
        chat, inputs=chatbot, outputs=[chatbot, audio_output, image_output]
    )

ui.launch(inbrowser=True, auth=("ed", "bananas"))
```

### 4.5 Exercício de fechamento

O exercício da semana pede uma versão própria do assistente de perguntas técnicas da Semana 1, com interface Gradio, streaming, prompt de sistema com especialidade, troca de modelo e, como bônus, uma ferramenta e entrada de áudio. O notebook dá a estrutura mínima, e o trabalho real está em montar as peças anteriores.

## 5. Boas Práticas, Armadilhas e Otimizações

**Armadilhas encontradas no código**

- **Bug no retorno de cidades (Day 5).** Dentro do laço `while`, a linha `responses, cities = handle_tool_calls_and_return_cities(message)` sobrescreve `cities` a cada iteração. Se o modelo fizer duas consultas em sequências diferentes, só a última cidade chega à função de imagem. A correção é acumular: `cities.extend(novas_cidades)`.
- **Credenciais fixas no código.** `auth=("ed", "bananas")` e a senha de exemplo aparecem em vários notebooks. Em produção, leia credenciais de variáveis de ambiente.
- **Duplicação de definições.** A função `chat` é redefinida várias vezes ao longo dos notebooks. Em código de produção, mantenha uma única versão e teste-a isoladamente.
- **Retorno sem validação.** `handle_tool_calls` ignora chamadas a funções desconhecidas e não devolve nada para elas. Isso pode fazer o modelo entrar em laço ou responder sem dados. Sempre devolva uma resposta, mesmo que seja um erro.
- **Uso de `tool_calls[0]` (Day 4, versão inicial).** A primeira implementação processa só a primeira chamada. A versão com `for` corrige isso; use sempre a iteração completa.

**Custo**

- Cada imagem custa cerca de 3 centavos, e cada resposta com áudio gera uma chamada de TTS. Um assistente que gera imagem a cada consulta pode ficar caro rapidamente. Considere gerar imagens só sob demanda explícita.
- Raciocínio alto (`reasoning_effort` alto) multiplica o custo de saída. Use o mínimo que atenda à tarefa e teste a qualidade antes de subir o nível.
- O histórico cresce a cada turno e é reenviado inteiro. Em conversas longas, limite o número de mensagens enviadas ou resuma o início da conversa.

**Cache e desempenho**

- Ao montar prompts com contexto grande (documentos, manuais, catálogos), coloque o conteúdo estável no começo para ativar o cache.
- Para modelos locais, verifique a RAM disponível antes de baixar modelos grandes. Um `gpt-oss:20b` exige cerca de 16 GB.

**Segurança e privacidade**

- Ferramentas que alteram dados (como reservas) precisam de validação e, idealmente, de confirmação do usuário antes da execução. O modelo pode pedir uma ação com argumentos errados.
- Gradio com `share=True` cria um túnel público para a sua máquina. Use com cuidado e, em redes corporativas, evite, porque antivírus e firewalls podem bloquear.
- Não envie dados sensíveis de clientes a provedores externos sem verificar as políticas de retenção e uso.

**Escolha de modelo**

- Compare modelos com a mesma pergunta antes de escolher. O próprio notebook mostra que modelos pequenos com pouco raciocínio erram problemas que modelos maiores resolvem.
- Para comparações sistemáticas, o curso reserva a Semana 4 para métodos mais científicos. O experimento com OpenRouter em `extra.ipynb` (gerar um SVG de um panda de patins) é divertido, mas não substitui uma avaliação formal.

## 6. Resumo Executivo e Checklist de Revisão

**Em poucas palavras:** a Semana 2 transforma chamadas isoladas em produtos. Um padrão de API permite trocar de provedor sem reescrever o código, e a escolha do modelo e do esforço de raciocínio define o equilíbrio entre custo e qualidade. O Gradio transforma funções Python em interfaces com streaming. As *tools* dão ao modelo a capacidade de agir, consultando bancos e executando funções, e um laço `while` permite que ele encadeie essas ações. Por fim, combinar texto, voz e imagem produz um assistente multimodal, que é o formato de muitos produtos de atendimento ao cliente.

**Checklist do Engenheiro:**

- [ ] Trocar de provedor usando o mesmo cliente, alterando apenas `base_url` e `api_key`, e identificar quando é melhor usar a biblioteca nativa.
- [ ] Escolher `reasoning_effort` com base no custo e na dificuldade da tarefa, e explicar o conceito de inference-time scaling.
- [ ] Organizar um prompt do conteúdo mais estável para o mais variável, para aproveitar o cache de prompt.
- [ ] Implementar uma ferramenta completa: descrição, laço `while`, execução com `json.loads` e devolução com `tool_call_id`.
- [ ] Construir uma interface Gradio com streaming, usando `yield`, e escolher entre `Interface`, `ChatInterface` e `Blocks`.
- [ ] Identificar os problemas do capítulo: o bug de `cities` sobrescrito, credenciais fixas e a falta de confirmação em ferramentas que alteram dados.