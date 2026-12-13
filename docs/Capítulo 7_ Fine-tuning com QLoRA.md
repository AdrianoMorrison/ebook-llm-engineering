# Capítulo 7: "The Price Is Right" — Fine-tuning de um Modelo Open-Source com QLoRA

## 1. Visão Geral e Objetivo do Módulo

No Capítulo 6, ajustamos um modelo fechado (GPT-4.1 nano) pela API da OpenAI. Neste módulo, o desafio muda de natureza: **treinamos um modelo open-source**, o Llama 3.2 3B, com pesos que podemos baixar, armazenar e executar na nossa própria infraestrutura.

Esse movimento resolve problemas reais de engenharia de IA:

- **Controle total sobre o modelo**: não dependemos de mudanças de preço, descontinuação ou alterações de comportamento de um provedor.
- **Privacidade**: os dados de produtos e preços não precisam sair do ambiente.
- **Custo previsível de inferência**: depois de treinado, o modelo roda em hardware próprio ou em GPUs alugadas.
- **Viabilidade em hardware modesto**: com técnicas de quantização, um modelo de 3 bilhões de parâmetros cabe em uma GPU de consumo, que é o motivo de o curso usar Google Colab.

O objetivo continua sendo estimar o preço de um produto a partir da sua descrição. O módulo cobre a esteira completa em cinco dias: **QLoRA** (Dia 1), **preparação dos prompts e do modelo base** (Dia 2), **treino** (Dias 3 e 4) e **avaliação** (Dia 5).

Um detalhe de transparência: os notebooks de treino e avaliação dos Dias 3, 4 e 5 foram entregues apenas com links para o Google Colab, sem o código no arquivo. Por isso, este capítulo explica o treino a partir da teoria, da configuração que o Dia 1 descreve e dos dados preparados no Dia 2. Onde algo for inferido e não estiver no código fornecido, a seção indica isso.

---

## 2. Fundamentos Teóricos e Conceitos-Chave

### 2.1 Por que fine-tuning de modelos grandes é caro

Um modelo de 3B parâmetros armazenado em precisão de 16 bits (`float16` ou `bfloat16`) ocupa cerca de **6 GB** só nos pesos. O treino exige memória adicional para:

- **Gradientes**: um valor por parâmetro treinável.
- **Estados do otimizador**: o Adam guarda duas médias por parâmetro (primeiro e segundo momento), o que pode triplicar ou quadruplicar a memória.
- **Ativações**: resultados intermediários guardados para o *backward pass*.

Treinar todos os parâmetros de um modelo de 3B em precisão total facilmente passa de 40 GB. Isso é o problema que o QLoRA resolve.

### 2.2 Quantização

**Quantização** é reduzir a precisão numérica dos pesos. Em vez de 16 bits por número, usamos 4 bits, o que reduz a memória dos pesos a aproximadamente um quarto.

Uma analogia útil: pense em uma foto. A versão de 16 bits tem muitas cores finas; a de 4 bits tem menos tons, mas ainda reconhecemos a cena. A pergunta de engenharia é quanta qualidade perdemos no caminho.

O QLoRA usa o formato **NF4** (*NormalFloat 4-bit*), que distribui os 16 níveis possíveis de forma otimizada para pesos de redes neurais, que costumam seguir uma distribuição aproximadamente normal. Além disso, aplica **double quantization**: a própria constante de escala usada na quantização também é quantizada, economizando mais alguns bits por parâmetro.

Ponto crucial: **os pesos quantizados são congelados**. Não treinamos neles diretamente. O treino acontece em outro lugar.

### 2.3 LoRA: treinar um pequeno adaptador

**LoRA** (*Low-Rank Adaptation*) parte de uma observação: a mudança de pesos necessária para adaptar um modelo a uma tarefa específica tende a ter baixa dimensionalidade intrínseca. Em vez de atualizar uma matriz de pesos grande `W`, o LoRA acrescenta uma correção de posto baixo:

```
W' = W + (B × A)
```

onde `A` e `B` são matrizes pequenas, com um número de colunas e linhas chamado **rank** (`r`, tipicamente entre 8 e 64). Se `W` tem dimensão 4096 × 4096 (cerca de 16 milhões de parâmetros), um LoRA de rank 16 treina apenas cerca de 131 mil parâmetros, menos de 1% do total.

Na prática:

- O modelo base (`W`) fica congelado.
- Apenas `A` e `B` recebem gradientes e são atualizados.
- Ao final, os adaptadores são pequenos (dezenas de MB) e podem ser salvos separadamente.

Uma analogia: o modelo base é um livro didático completo. O LoRA é um caderno de anotações colado nas margens. Você não reimprime o livro; guarda apenas as anotações específicas para o seu curso.

### 2.4 QLoRA: juntando os dois

**QLoRA** combina as duas ideias: o modelo base é carregado **quantizado em 4 bits e congelado**, e sobre ele treinamos **adaptadores LoRA em precisão maior**. O resultado é um treino de modelos grandes em GPUs modestas com perda de qualidade pequena.

Mais um recurso importante: os **paged optimizers**. Eles transferem os estados do otimizador para a memória da CPU quando a GPU está cheia, evitando erros de *out of memory* em picos de uso.

### 2.5 Modelo base versus modelo ajustado

O **modelo base** (`meta-llama/Llama-3.2-3B`) é pré-treinado para prever o próximo token em grandes volumes de texto. Ele não sabe seguir instruções de forma confiável, e muito menos estimar preços no formato que queremos. Por isso o notebook do Dia 2 avalia o modelo base com `prompt` e `completion`, e o Dia 1 ilustra o ganho que o fine-tuning deve trazer. O erro do base (110,72 no gráfico final) é o pior de todos os modelos testados, o que confirma a necessidade do ajuste.

### 2.6 Tokens e truncamento

Modelos de linguagem não leem caracteres; leem **tokens**, fragmentos de palavras definidos pelo tokenizer. Uma palavra comum pode ser um token; um código de modelo como `XJ-4471B` pode virar cinco ou seis.

Como o custo de treino cresce com o tamanho da sequência, é preciso decidir um limite. O Dia 2 estabelece `CUTOFF = 110` tokens para o resumo do produto. Isso é uma decisão de compromisso: sequências menores treinam mais rápido, mas podem cortar informação útil.

---

## 3. Stack Tecnológica e Bibliotecas

As ferramentas abaixo aparecem explicitamente nos notebooks fornecidos ou são inferidas do contexto do curso. A distinção está indicada na última coluna.

| Ferramenta | Papel no projeto | Origem |
| --- | --- | --- |
| `transformers` (Hugging Face) | Carrega o tokenizer (`AutoTokenizer`) e o modelo base Llama 3.2 3B | Notebook (Dia 2) |
| `huggingface_hub` | Autenticação (`login`) e leitura/publicação de datasets | Notebook (Dias 1 e 2) |
| `pricer` (módulo do curso) | Classe `Item`, com `count_tokens`, `make_prompts`, `push_prompts_to_hub` | Notebook (Dia 2) |
| `matplotlib` | Histogramas de tokens por item | Notebook (Dia 2) |
| `plotly` | Gráfico comparativo final de erros entre modelos | Notebook (results) |
| `tqdm` | Barras de progresso | Notebook (Dia 2) |
| `python-dotenv` | Carrega `HF_TOKEN` de um `.env` | Notebook (Dia 2) |
| `peft` | Implementa os adaptadores LoRA | Inferido (padrão do QLoRA) |
| `bitsandbytes` | Quantização 4-bit NF4 e paged optimizers | Inferido (padrão do QLoRA) |
| `trl` | Trainer supervisionado (SFT) para treino de LLMs | Inferido (padrão do curso) |

A combinação `transformers` + `peft` + `bitsandbytes` é o ecossistema padrão para QLoRA. As bibliotecas do Dia 1 não estão no arquivo, então as ligo ao QLoRA por convenção da comunidade, e não por código visto.

Vale notar o contraste com o Capítulo 6: lá, a biblioteca `litellm` abstraía provedores. Aqui, a abstração é o próprio `transformers`, que oferece uma interface única para milhares de modelos abertos.

---

## 4. Arquitetura e Passo a Passo da Implementação

A esteira deste módulo tem cinco etapas, e o fluxo de dados é o seguinte:

```
Dataset items_full (Capítulo 6)
  └─> Dia 2: tokenizer + make_prompts  ──>  items_prompts_full (prompt + completion)
        └─> Dias 3-4: QLoRA sobre Llama 3.2 3B 4-bit  ──>  adaptadores LoRA
              └─> Dia 5: inferência + avaliação no conjunto de teste  ──>  erro em US$
```

### 4.1 Dia 1: QLoRA (conceitual)

O notebook do Dia 1 é uma introdução com link para o Colab. A parte prática que ele descreve é a configuração do modelo quantizado, que, pelo padrão do QLoRA, seria algo como:

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# Configuração da quantização 4-bit NF4 com double quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                      # pesos carregados em 4 bits
    bnb_4bit_quant_type="nf4",              # formato NormalFloat 4-bit
    bnb_4bit_use_double_quant=True,         # quantiza também as constantes de escala
    bnb_4bit_compute_dtype="bfloat16",      # cálculos feitos em precisão maior
)

# Modelo base congelado e quantizado
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B",
    quantization_config=bnb_config,
    device_map="auto",                      # distribui camadas entre GPU e CPU se necessário
)
```

Esse trecho é ilustrativo e não foi extraído do notebook, que não contém código. Ele mostra as decisões que o QLoRA envolve: o tipo de quantização, o formato de cálculo e a alocação de dispositivos.

### 4.2 Dia 2: Preparação dos dados e do modelo base

Este é o único notebook com código completo de preparação, e ele tem um fluxo bem definido.

**Carregamento e tokenizer.** O dataset de itens é baixado do Hub e o tokenizer do modelo base é carregado. Usar o tokenizer do modelo exato é obrigatório: cada modelo tem seu vocabulário, e tokens de um não significam nada para outro.

```python
BASE_MODEL = "meta-llama/Llama-3.2-3B"
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# Quantos tokens tem o resumo de cada produto?
token_counts = [item.count_tokens(tokenizer) for item in tqdm(items)]
```

**Escolha do corte.** O histograma de tokens guia a decisão do limite. O notebook calcula quantos itens seriam truncados com o corte de 110 tokens. Essa métrica deve ser verificada a cada mudança do dataset, porque ela mostra o custo, em informação perdida, de cada limite escolhido.

```python
CUTOFF = 110
cut = len([count for count in token_counts if count > CUTOFF])
print(f"With this CUTOFF, we will truncate {cut:,} items which is {cut/len(items):.1%}")
```

**Construção dos pares prompt e completion.** Este é o ponto mais importante do Dia 2. Os itens de treino e validação recebem a resposta esperada (`completion`), e os itens de teste recebem apenas o prompt, porque é ali que o modelo vai prever:

```python
# Treino e validação: prompt + resposta correta
for item in tqdm(train + val):
    item.make_prompts(tokenizer, CUTOFF, True)

# Teste: apenas o prompt; a resposta é o que será avaliado
for item in tqdm(test):
    item.make_prompts(tokenizer, CUTOFF, False)
```

O argumento booleano controla a inclusão do `completion`. Essa separação evita que o modelo "veja a resposta" durante a avaliação, o que seria vazamento de dados.

**Verificação dos prompts.** Antes de treinar, o notebook imprime um exemplo de teste completo. Esse passo parece burocrático, mas é onde se descobrem erros de formatação, como um prompt sem o marcador de fim ou um preço mal formatado.

**Publicação.** Os prompts são enviados ao Hub como datasets separados (`items_prompts_full` e `items_prompts_lite`), para que os Dias 3 a 5 possam carregá-los diretamente.

### 4.3 Dias 3 e 4: Treino (inferido)

O notebook dos Dias 3 e 4 contém apenas o link do Colab. Pelo que o Dia 1 descreve e pelo padrão do QLoRA, o treino segue a estrutura abaixo. Esse trecho é uma reconstrução, e os hiperparâmetros exatos devem ser conferidos no Colab original.

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,                                   # rank dos adaptadores
    lora_alpha=32,                          # fator de escala da correção LoRA
    lora_dropout=0.05,                      # regularização nos adaptadores
    target_modules=["q_proj", "v_proj"],    # camadas de atenção que recebem LoRA
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()          # costuma mostrar menos de 1% treinável
```

A escolha de `target_modules` merece atenção. Aplicar LoRA apenas nas projeções de atenção (`q_proj`, `v_proj`) é o padrão mais barato. Estendê-lo às camadas de MLP aumenta a capacidade do adaptador, com custo de memória e tempo.

Os pontos críticos do treino, independentemente da biblioteca, são:

- **Função de perda apenas sobre o `completion`.** O modelo deve ser penalizado pelo erro na resposta, não pelo prompt. Trainers supervisionados fazem isso mascarando os tokens do prompt com um índice especial.
- **Taxa de aprendizado baixa.** Para adaptadores LoRA, valores típicos ficam na faixa de `1e-4` a `2e-4`.
- **Épocas e checkpoints.** Salvar checkpoints periodicamente permite recuperar o treino se a sessão do Colab cair, o que é comum.

### 4.4 Dia 5: Avaliação

A avaliação usa o mesmo conjunto de teste e a mesma métrica dos capítulos anteriores: erro absoluto médio em dólares. O gráfico final, gerado no notebook `results`, organiza os resultados de forma a permitir a comparação entre todas as abordagens:

```python
results = [
    ("Constant", "gray", 106.18),
    ("XGBoost", "gray", 68.23),
    ("Deep Neural Network", "orange", 46.49),
    ("Base Llama 3.2 4 bit", "darkred", 110.72),
    ("Fine-tuned Lite", "red", 65.40),
    ("Fine-tuned Full", "red", 39.85),
    # ... demais modelos ...
]
```

A cor de cada barra codifica a família do modelo (linha de base, humano, rede neural, LLM de fronteira, modelo base, modelo ajustado), o que facilita a leitura do gráfico. Essa é uma boa prática de visualização: a cor deve carregar significado, não ser decorativa.

---

## 5. Boas Práticas, Armadilhas e Otimizações

### 5.1 Memória e GPU

- **Comece pela versão lite.** O próprio `LITE_MODE` do Dia 2 existe para testar a esteira inteira com dados menores antes de gastar a cota da GPU.
- **Use `bfloat16` no cálculo**, não `float16`. O `bfloat16` tem a mesma faixa dinâmica do `float32`, o que evita estouros numéricos no treino.
- **Monitore a memória.** Chamar `torch.cuda.empty_cache()` entre experimentos e reiniciar o runtime após erros de *out of memory* evita fragmentação.
- **Gradient checkpointing** troca computação por memória: recalcula ativações no backward em vez de armazená-las. É útil quando o batch não cabe.

### 5.2 Dados e tokenização

- **O tokenizer deve ser o do modelo base.** Usar outro tokenizer produz IDs sem sentido e um treino que parece funcionar, mas aprende lixo. É um erro silencioso e difícil de detectar.
- **O corte de tokens tem custo.** Com `CUTOFF = 110`, uma fração dos itens é truncada. Se a informação de preço estiver no fim da descrição, o truncamento a remove e o modelo perde o sinal mais importante. Verifique isso.
- **Mascare o prompt na perda.** Treinar também sobre o prompt desperdiça capacidade e pode deixar o modelo aprendendo a repetir descrições.
- **Não vaze o teste.** Os itens de teste recebem apenas o prompt. Garantir essa separação é a principal defesa contra resultados inflados.

### 5.3 Armadilhas observadas no material

- **Notebooks sem código.** Os Dias 3, 4 e 5 existem apenas como links para o Colab. Quem depender do arquivo local não consegue reproduzir o treino. Vale salvar o código dentro do repositório do projeto.
- **Nomes inconsistentes entre o gráfico e os capítulos anteriores.** O notebook de resultados reporta `GPT 4.1 Nano (Fine-tuned)` com erro de 75,91, enquanto o Capítulo 6 registrava 67,75 para o mesmo tipo de experimento com 20.000 exemplos. Os dois números podem vir de configurações diferentes, mas o gráfico não deixa isso explícito. Documente o número de exemplos, épocas e versão do conjunto de teste em cada resultado.
- **Dois "Claude" no gráfico.** O Capítulo 6 testou `claude-opus-4-5`, e o gráfico final mostra `Claude 4.5 Sonnet`. Modelos diferentes não devem ser comparados como se fossem o mesmo sem indicar a diferença.
- **Modelo de rede neural ambíguo.** O gráfico tem duas redes: `Neural Network` (63,97) e `Deep Neural Network` (46,49). A primeira corresponde à rede de 8 camadas do Capítulo 6; a segunda, pela posição no gráfico, parece ser a rede do ciclo atual. Nomeie cada uma pela arquitetura para não confundir.
- **Função de cor com ordem de lista.** O gráfico usa `zip(*results)`, o que funciona bem, mas exige que todas as tuplas tenham exatamente três elementos. Um erro de digitação em uma linha quebra o gráfico inteiro.

### 5.4 Custo e decisão de arquitetura

Os resultados registrados no gráfico oferecem uma leitura direta de custo-benefício:

- **O modelo base sem ajuste (110,72) é o pior de todos**, pior que a média constante (106,18). Um LLM não ajustado, por maior que seja, não entende o formato da tarefa sem treino.
- **O modelo ajustado completo (39,85) é o melhor do gráfico**, abaixo de GPT 5.1 (44,74), Gemini 3 Pro (50,54) e da rede neural profunda (46,49). Um modelo de 3B bem ajustado pode superar modelos de fronteira usados sem treino.
- **A versão lite (65,40) fica bem atrás da completa**, o que confirma que o volume de dados de treino importa.
- **Humano (87,62)** foi superado por praticamente todos os modelos, com exceção do baseline constante e da regressão linear. Isso reforça que a estimativa de preço a partir de texto é um problema em que o julgamento humano não é um padrão de excelência.

A lição de custo é que o **fine-tuning de um modelo pequeno, com dados de qualidade, pode ser a melhor relação entre precisão, custo de inferência e controle**, desde que a infraestrutura de treino esteja pronta.

---

## 6. Resumo Executivo e Checklist de Revisão

**Resumo.** Este módulo leva a esteira de preços para o mundo dos modelos open-source. Com QLoRA, um Llama 3.2 3B é carregado com pesos em 4 bits, congelado, e recebe adaptadores LoRA treináveis, o que torna o treino viável em uma GPU de Colab. O Dia 2 prepara os dados com o tokenizer do modelo, define um corte de tokens e separa prompts de completions para evitar vazamento. Os resultados mostram que o modelo ajustado completo alcança o menor erro do estudo (US$ 39,85), superando modelos de fronteira usados sem treino, enquanto o modelo base sem ajuste fica entre os piores. O aprendizado central é que **o fine-tuning transforma um modelo generalista em um especialista barato e controlável**, e que a validade dos resultados depende de documentar com precisão as configurações de cada experimento.

### Checklist do Engenheiro

1. **Use o tokenizer exato do modelo base** em toda a preparação de dados. Tokenizers diferentes produzem treinos que falham em silêncio.
2. **Escolha o corte de tokens olhando a perda de informação**, não apenas o tamanho médio. Verifique se o preço, que é o sinal mais importante, sobrevive ao truncamento.
3. **Separe prompt e completion** e calcule a perda apenas sobre a resposta. Os itens de teste devem conter somente o prompt.
4. **Configure QLoRA com intenção**: quantização NF4, double quantization, `bfloat16` no cálculo e rank e módulos alvo do LoRA justificados.
5. **Documente cada experimento** com número de exemplos, épocas, rank, versão do dataset e conjunto de teste, para que a comparação entre modelos seja honesta.
6. **Guarde o código fora do Colab.** Notebooks só com links não são reproduzíveis. Salve o treino no repositório junto com as configurações usadas.