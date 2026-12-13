# Capítulo 1: Do Chat à API — Fundamentos de LLMs, Chamadas Stateless e o Primeiro Gerador de Conteúdo Corporativo

## 1. Visão Geral e Objetivo do Módulo

A Semana 1 do curso *LLM Engineering* tem um objetivo claro: tirar o modelo de linguagem da caixa de chat e colocá-lo dentro do seu próprio código. Até aqui, a maioria das pessoas usa LLMs pela interface do ChatGPT ou do Claude, onde toda a complexidade fica escondida. Engenharia de IA começa quando você passa a controlar essa complexidade: quais mensagens são enviadas, qual modelo é chamado, quanto isso custa, onde os dados trafegam e como a resposta é transformada em algo útil.

Na prática, este módulo resolve quatro problemas reais de engenharia:

1. **Como chamar um LLM programaticamente.** Usar a API de *Chat Completions* com uma requisição HTTP simples ou com a biblioteca cliente.
2. **Como trocar de provedor sem reescrever o sistema.** A mesma biblioteca funciona com OpenAI, Google Gemini e Ollama (modelos locais), desde que o endpoint seja compatível.
3. **Como dar a ilusão de memória a um modelo que não tem memória.** Um dos pontos mais importantes do módulo, e um dos mais mal compreendidos.
4. **Como montar um pipeline de múltiplas chamadas.** O projeto final do módulo transforma um site corporativo em uma brochura, usando um LLM para escolher links relevantes e outro para escrever o texto.

O projeto de referência é uma ferramenta que, dado o nome de uma empresa e o endereço do seu site, gera uma brochura em Markdown destinada a clientes, investidores e candidatos a vaga. O Day 1 do curso resumia uma página web; o Day 5 expande essa ideia para um fluxo de geração de conteúdo com múltiplas etapas.

## 2. Fundamentos Teóricos e Conceitos-Chave

### 2.1 Chat Completions: "dada esta conversa, qual deve ser a próxima fala?"

O nome da API já explica o mecanismo. Um LLM, em sua essência, é um modelo que prevê o próximo token de uma sequência. A API de *Chat Completions* organiza essa sequência como uma lista de mensagens, cada uma com um papel (*role*):

- **`system`**: instruções gerais de comportamento, como a persona e o formato esperado.
- **`user`**: a mensagem de quem está usando o sistema.
- **`assistant`**: respostas anteriores do modelo, usadas para dar contexto.

Esse formato foi criado pela OpenAI, mas se tornou um padrão de fato. Praticamente todos os provedores o adotam, o que é a base para a interoperabilidade que o curso explora.

### 2.2 Tokens: a unidade real de trabalho do modelo

Um LLM não enxerga palavras, e sim **tokens**, fragmentos de texto que podem ser palavras inteiras, partes de palavras ou pontuação. O Day 4 demonstra isso com a biblioteca `tiktoken`:

```python
import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4.1-mini")
tokens = encoding.encode("Hi my name is Ed and I like banoffee pie")

for token_id in tokens:
    print(f"{token_id} = {encoding.decode([token_id])}")
```

A lição prática é que **custo, latência e limite de contexto são medidos em tokens, não em palavras**. Um texto em português, por exemplo, costuma consumir mais tokens que o equivalente em inglês, porque o vocabulário de muitos tokenizadores foi treinado com mais texto em inglês. Ao estimar o custo de um sistema, sempre conte tokens.

### 2.3 Statelessness: o modelo não tem memória

Este é o conceito central do Day 4. **Cada chamada a um LLM é completamente independente.** O modelo não guarda nada entre uma requisição e outra. Quando um chatbot parece lembrar do seu nome, é porque a aplicação reenviou a conversa inteira na nova requisição.

O notebook demonstra isso de forma direta. Primeiro, enviamos:

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hi! I'm Ed!"}
]
```

Depois, em uma nova chamada, perguntamos "What's my name?" sem incluir a apresentação anterior. O modelo não sabe a resposta. Quando a conversa anterior é incluída na lista, a resposta vem corretamente:

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hi! I'm Ed!"},
    {"role": "assistant", "content": "Hi Ed! How can I assist you today?"},
    {"role": "user", "content": "What's my name?"}
]
```

**Analogia prática:** pense no LLM como um atendente que esquece tudo ao final de cada ligação. Para que ele pareça lembrar do cliente, você precisa colocar na mesa, a cada nova ligação, o histórico completo do atendimento. A "memória" é o histórico que você reenvia, não uma propriedade do modelo.

**Consequência econômica:** como a conversa inteira é reenviada, o custo cresce a cada turno. Uma conversa de 50 mensagens paga pelos tokens de todas as anteriores. O curso aceita esse custo como parte do funcionamento, mas em produção ele precisa ser gerenciado com técnicas como truncamento do histórico, resumos progressivos ou recuperação seletiva de mensagens.

### 2.4 Endpoints compatíveis com OpenAI

Como a API de Chat Completions virou padrão, provedores como o Google e o próprio Ollama passaram a oferecer endpoints com o mesmo formato. Isso permite usar a mesma biblioteca cliente, trocando apenas a URL base e a chave:

```python
from openai import OpenAI

gemini = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=google_api_key)
ollama = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
```

Vale destacar um detalhe que costuma confundir iniciantes: a biblioteca `openai` é apenas um cliente HTTP. Ela não contém modelos da OpenAI. Quando apontamos para o Ollama, nenhuma chamada sai da máquina; o modelo `llama3.2` roda localmente.

### 2.5 Modelos locais com Ollama

O Ollama é um runtime que baixa e executa modelos open-source no seu computador. Ao rodar `ollama pull llama3.2`, o modelo é baixado, e o servidor passa a responder em `http://localhost:11434`.

Há um *trade-off* explícito no curso:

| Aspecto | Modelos de fronteira (API paga) | Modelos locais (Ollama) |
| --- | --- | --- |
| Custo por chamada | Pequeno, mas cobrado | Zero |
| Privacidade | Dados saem da máquina | Dados não saem da máquina |
| Capacidade | Geralmente superior | Limitada pelo hardware |
| Requisitos | Chave de API e internet | Memória RAM/VRAM suficiente |

O README alerta para não usar o `llama3.3` (70 bilhões de parâmetros) em computadores domésticos, e sugere o `llama3.2` ou, em máquinas menores, o `llama3.2:1b`. Regra de bolso: o modelo precisa caber na memória disponível, senão o sistema começa a paginar e a velocidade despenca.

### 2.6 Pipelines de múltiplas chamadas

O Day 5 introduz uma ideia que se tornará central nas semanas seguintes: **usar um LLM como um componente dentro de um fluxo maior**, em que a saída de uma etapa alimenta a próxima. Isso é o embrião de padrões de *Agentic AI*, que serão explorados em profundidade na Semana 8.

O projeto da brochura usa duas etapas com responsabilidades distintas:

1. **Seleção de links:** o modelo lê uma lista de URLs e decide quais são relevantes (página "Sobre", "Carreiras", "Clientes"). Essa é uma tarefa de compreensão semântica que seria muito difícil de codificar com regras fixas.
2. **Geração da brochura:** o modelo recebe o conteúdo das páginas escolhidas e escreve o documento final.

Separar as responsabilidades facilita depuração, troca de modelos por etapa e controle de custo: a etapa de seleção pode usar um modelo barato, enquanto a escrita pode usar um modelo mais capaz.

### 2.7 Saída estruturada e *one-shot prompting*

Quando o código precisa processar a resposta do modelo, texto livre é um problema. O Day 5 resolve isso pedindo JSON e fornecendo um **exemplo** no prompt, técnica chamada de *one-shot prompting*:

```python
link_system_prompt = """
You are provided with a list of links found on a webpage.
...
You should respond in JSON as in this example:

{
    "links": [
        {"type": "about page", "url": "https://full.url/goes/here/about"},
        {"type": "careers page", "url": "https://another.full.url/careers"}
    ]
}
"""
```

O notebook menciona que existe uma técnica mais robusta, chamada *Structured Outputs*, em que o modelo é obrigado a respeitar um esquema definido. Ela será vista na Semana 8. A abordagem por exemplo no prompt funciona bem, mas não oferece garantias: o modelo pode, eventualmente, devolver JSON malformado ou campos com nomes diferentes.

## 3. Stack Tecnológica e Bibliotecas

| Ferramenta | Papel no projeto |
| --- | --- |
| `openai` (cliente Python) | Cliente HTTP para a API de Chat Completions. Usado com OpenAI, Gemini e Ollama, trocando apenas `base_url` e `api_key`. |
| `python-dotenv` (`load_dotenv`) | Carrega chaves de API do arquivo `.env` para variáveis de ambiente, evitando que segredos fiquem escritos no código. |
| `requests` | Faz chamadas HTTP diretas. Usado no Day 2 para mostrar o que o cliente `openai` faz por baixo dos panos. |
| `tiktoken` | Tokenizador oficial da OpenAI. Permite contar e inspecionar tokens localmente, sem chamar a API. |
| `IPython.display` (`display`, `update_display`, `Markdown`) | Renderiza Markdown no notebook e permite atualizar a saída em tempo real, para o efeito de digitação do streaming. |
| `scraper` (módulo auxiliar do curso) | Funções `fetch_website_links` e `fetch_website_contents`, que extraem links e texto de páginas web. Não está incluído no material analisado. |
| Ollama | Runtime local para modelos open-source como `llama3.2` e `deepseek-r1:1.5b`. |
| Modelos usados | `gpt-4.1-mini`, `gpt-4o-mini`, `gpt-5-nano` (OpenAI), `gemini-3.1-flash-lite` (Google), `llama3.2` e `deepseek-r1:1.5b` (locais). |

Uma observação importante: o README recomenda, para economizar, os modelos mais baratos de cada provedor. Os notebooks, porém, usam modelos diferentes em cada etapa. Essa inconsistência é um bom exercício de revisão: escolha um modelo por etapa de acordo com o custo-benefício real, não por hábito.

## 4. Arquitetura e Passo a Passo da Implementação

### 4.1 Fluxo geral do projeto da brochura

```
URL da empresa
   │
   ▼
[1] fetch_website_links(url)          → lista bruta de links da página inicial
   │
   ▼
[2] select_relevant_links(url)        → LLM escolhe links úteis e devolve JSON
   │
   ▼
[3] fetch_website_contents(...)       → texto da página inicial + páginas escolhidas
   │
   ▼
[4] get_brochure_user_prompt(...)     → monta o prompt e trunca em 5.000 caracteres
   │
   ▼
[5] stream_brochure(...)              → LLM escreve a brochura, com streaming
   │
   ▼
Brochura em Markdown renderizada no notebook
```

### 4.2 Etapa 1: seleção de links com JSON

A função central da etapa de seleção envia o prompt de sistema e a lista de links ao modelo, pedindo resposta em JSON:

```python
def select_relevant_links(url):
    response = openai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": link_system_prompt},
            {"role": "user", "content": get_links_user_prompt(url)}
        ],
        response_format={"type": "json_object"}  # força o modelo a devolver JSON válido
    )
    result = response.choices[0].message.content
    links = json.loads(result)  # converte a string em dicionário Python
    return links
```

O parâmetro `response_format={"type": "json_object"}` garante que a saída seja JSON sintaticamente válido, mas não garante o *esquema*. Por isso, o código depois acessa `links['links']` e espera que cada item tenha `type` e `url`. Em produção, valide essa estrutura antes de usá-la.

O prompt do usuário também faz um trabalho importante: pede que links relativos como `/about` sejam convertidos em URLs completas e que termos de uso, política de privacidade e e-mails sejam ignorados. Instruções negativas como essas são eficazes, mas funcionam melhor quando acompanhadas de um exemplo positivo.

### 4.3 Etapa 2: geração da brochura

A função de montagem do prompt concatena o conteúdo da página inicial com o conteúdo de cada link selecionado:

```python
def fetch_page_and_all_relevant_links(url):
    contents = fetch_website_contents(url)
    relevant_links = select_relevant_links(url)
    result = f"## Landing Page:\n\n{contents}\n## Relevant Links:\n"
    for link in relevant_links['links']:
        result += f"\n\n### Link: {link['type']}\n"
        result += fetch_website_contents(link["url"])
    return result
```

Em seguida, o prompt do usuário é truncado para no máximo 5.000 caracteres:

```python
user_prompt = user_prompt[:5_000]  # limite de contexto e custo
```

Essa linha é uma decisão de engenharia deliberada. Ela protege o custo e a latência, mas pode cortar informações importantes do fim da página. Uma alternativa seria priorizar as seções mais relevantes ou resumir cada página separadamente antes de juntá-las.

### 4.4 Streaming: a experiência de "digitação"

A versão final gera a brochura com *streaming*, em que os tokens chegam aos poucos conforme são produzidos:

```python
def stream_brochure(company_name, url):
    stream = openai.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": brochure_system_prompt},
            {"role": "user", "content": get_brochure_user_prompt(company_name, url)}
        ],
        stream=True  # ativa o modo de streaming
    )

    response = ""
    display_handle = display(Markdown(""), display_id=True)  # cria um bloco que pode ser atualizado
    for chunk in stream:
        response += chunk.choices[0].delta.content or ''  # alguns chunks vêm sem conteúdo
        update_display(Markdown(response), display_id=display_handle.display_id)
```

Pontos críticos desse trecho:

- `stream=True` transforma a resposta em um iterador de pedaços (*chunks*), e não em um objeto único.
- `delta.content` pode ser `None` em alguns pedaços, por isso o `or ''`. Esquecer essa proteção causa erro de concatenação.
- `display_id` permite atualizar o mesmo bloco de saída, em vez de imprimir uma nova linha a cada token.

### 4.5 Personalidade por prompt

Uma das lições mais didáticas do Day 5 é que **o tom do resultado depende do prompt de sistema**, sem mudar uma linha do código. Basta trocar o `brochure_system_prompt` por uma versão que pede humor e ironia para obter uma brochura completamente diferente. Isso demonstra que o prompt de sistema é uma das principais alavancas de controle de um LLM.

## 5. Boas Práticas, Armadilhas e Otimizações

**Gestão de custo e contexto**

- Conte tokens antes de enviar. Um site grande pode gerar muito texto, e o custo sobe rápido quando há várias chamadas por execução.
- Use modelos pequenos para tarefas de classificação e seleção (como escolher links) e reserve modelos maiores para a escrita final.
- O truncamento em 5.000 caracteres é um corte bruto. Ele pode remover justamente a seção de carreiras ou de clientes. Se essa informação for importante, faça o corte por prioridade, não pelo fim do texto.

**Robustez da saída**

- `json.loads` falha se o modelo devolver algo que não seja JSON puro. Envolva a chamada em `try/except` e tenha uma estratégia de repetição ou fallback.
- Valide o esquema após o parse. Acessar `links['links']` assume que essa chave existe.

**Segurança e privacidade**

- Nunca escreva chaves de API diretamente no código. O padrão `load_dotenv` + `os.getenv` existe por isso, e o arquivo `.env` deve estar no `.gitignore`.
- Ao usar Ollama, os dados ficam na máquina. Ao usar APIs de fronteira, o conteúdo das páginas é enviado a terceiros. Em projetos com dados sensíveis, essa diferença pode ser decisiva.

**Armadilhas observadas no código**

- A função `select_relevant_links` aparece duas vezes no notebook. A segunda versão adiciona um `print` de depuração. Em projetos reais, mantenha uma única definição e use logging em vez de `print`.
- O notebook usa `gpt-5-nano` para seleção e `gpt-4.1-mini` para escrita. Confirme que os nomes de modelo estão disponíveis na sua conta, porque modelos mudam e são descontinuados.
- Scraping pode violar termos de uso de sites e ser bloqueado. Verifique `robots.txt` e os termos de cada site antes de automatizar a coleta.

**Performance local**

- Se o Ollama estiver lento, troque para um modelo menor, como `llama3.2:1b`, e ajuste a constante `MODEL`.
- Se o endpoint do Ollama não responder, verifique se o serviço está ativo com `ollama serve`.

## 6. Resumo Executivo e Checklist de Revisão

**Em poucas palavras:** um LLM é uma função stateless que recebe uma lista de mensagens e devolve a continuação mais provável. A "memória" de uma conversa é uma ilusão criada pela aplicação, que reenvia o histórico a cada chamada, e isso tem custo direto. A mesma biblioteca cliente funciona com provedores diferentes graças ao padrão de Chat Completions, o que permite trocar entre modelos de fronteira e modelos locais. Por fim, um LLM pode ser encadeado em pipelines, em que uma etapa decide e outra escreve, e o prompt de sistema é a principal ferramenta para controlar o resultado.

**Checklist do Engenheiro:**

- [ ] Explicar por que cada chamada a um LLM é stateless e como o histórico de mensagens cria a sensação de memória.
- [ ] Contar tokens com `tiktoken` e estimar o custo de uma conversa que cresce a cada turno.
- [ ] Trocar o provedor de um cliente `openai` alterando apenas `base_url` e `api_key`, e explicar o que não muda.
- [ ] Usar `response_format={"type": "json_object"}` e validar o esquema da resposta antes de consumi-la.
- [ ] Implementar streaming com `stream=True`, tratando chunks com `delta.content` nulo.
- [ ] Identificar onde o pipeline da brochura corre risco de custo excessivo, perda de informação e bloqueio de scraping, e propor uma mitigação para cada um.