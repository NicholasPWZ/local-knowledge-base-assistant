# Local Knowledge Base Assistant — Explicação Completa do Projeto

> Este documento explica **por quê** cada parte existe, **como** funciona,
> e **o que aconteceria** se ela não existisse ou fosse feita diferente.
> Leia em ordem — cada seção assume que você leu as anteriores.

---

## 1. O que é RAG e por que usamos

**RAG (Retrieval-Augmented Generation)** é uma técnica que resolve um problema fundamental dos LLMs:

> *O modelo sabe muito sobre o mundo, mas não sabe nada sobre os seus documentos.*

Você poderia simplesmente colocar todos os documentos no prompt, mas:
- Um PDF de 100 páginas tem ~80.000 tokens — caro e lento
- O LLM "presta menos atenção" a partes do meio de prompts longos (lost-in-the-middle)
- Você não sabe quais documentos são relevantes para cada pergunta

A solução do RAG é dividir o problema em dois:

1. **Antes da pergunta (ingestão):** processe os documentos uma vez, transforme em vetores, salve num banco vetorial
2. **Na hora da pergunta (query):** busque apenas os trechos relevantes, coloque só eles no prompt

```
INGESTÃO (roda uma vez):
  documentos → chunks → vetores → Chroma

QUERY (roda a cada pergunta):
  pergunta → vetor → busca no Chroma → top-k chunks → LLM → resposta
```

O LLM nunca vê os documentos completos. Ele só vê os ~5 trechos que o sistema julgou mais relevantes para aquela pergunta específica.

---

## 2. Arquitetura de pastas

```
app/
  core/           tipos e configuração compartilhados por todos os módulos
  ingestion/      lê arquivos do disco e retorna Document
  processing/     divide Document em Chunk
  embeddings/     converte texto em vetor numérico
  vectorstore/    persiste e busca vetores no Chroma
  retrieval/      orquestra embedder + vectorstore para uma pergunta
  generation/     monta prompt e chama o LLM
  services/       pipelines completos: ingestão e query
  cli/            interface de linha de comando (typer + rich)
  api/            interface HTTP (FastAPI)
  eval/           avaliação da qualidade do pipeline

data/
  docs/           coloque seus .md, .txt, .pdf aqui
  chroma/         banco vetorial gerado automaticamente (não commitar)
  eval_cases.json dataset de avaliação

scripts/
  run_eval.py     script para rodar avaliação via terminal

tests/            um arquivo de teste por módulo
```

**Por que essa separação?**
Cada pasta tem uma única responsabilidade. Se você quiser trocar o Chroma pelo Pinecone, só mexe em `vectorstore/`. Se quiser trocar o Gemini pelo Claude, só mexe em `generation/`. A troca não quebra nenhum outro módulo porque as interfaces (tipos `Document`, `Chunk`, etc.) permanecem iguais.

---

## 3. Fluxo completo de dados

### 3.1 Ingestão

```
data/docs/manual.pdf
         │
         ▼
load_pdf(path) → Document(
                   source = Path("data/docs/manual.pdf"),
                   content = "texto completo das páginas...",
                   metadata = {"file_type": "pdf", "page_count": 12}
                 )
         │
         ▼
chunk_document(doc) → [
  Chunk(chunk_id="manual.pdf:0", source=..., content="primeiros 512 chars..."),
  Chunk(chunk_id="manual.pdf:1", source=..., content="próximos 512 chars..."),
  ...18 chunks no total
]
         │
         ▼
embedder.embed_texts(["primeiros 512 chars...", "próximos 512 chars...", ...])
         │
         ▼
[
  [0.12, -0.45, 0.83, ...],   ← vetor do chunk 0 (384 números)
  [0.09,  0.71, -0.22, ...],  ← vetor do chunk 1
  ...
]
         │
         ▼
store.add_chunks(chunks, vectors)
         │
         ▼
data/chroma/ ← arquivos binários no disco (persistidos)
```

### 3.2 Query

```
"Qual é a política de reembolso?"
         │
         ▼
embedder.embed_query("Qual é a política de reembolso?")
         │
         ▼
[0.11, -0.43, 0.79, ...]   ← vetor da pergunta
         │
         ▼
store.search(query_vector, top_k=5)
         │  (Chroma compara o vetor da pergunta com todos os vetores
         │   usando similaridade de cosseno e retorna os 5 mais próximos)
         ▼
[
  Chunk(chunk_id="manual.pdf:3", content="Reembolsos são aceitos em até 30 dias..."),
  Chunk(chunk_id="faq.md:1",     content="Para solicitar reembolso, acesse..."),
  ...
]
         │
         ▼
generate_answer("Qual é a política...", chunks)
         │
         ▼
prompt = """
  You are a helpful assistant...
  Context:
  [Source: manual.pdf:3]
  Reembolsos são aceitos em até 30 dias...

  [Source: faq.md:1]
  Para solicitar reembolso, acesse...

  Question: Qual é a política de reembolso?
  Answer:
"""
         │
         ▼
Gemini API → "Segundo os documentos, reembolsos são aceitos em até 30 dias..."
         │
         ▼
GenerationResult(
  answer = "Segundo os documentos...",
  chunks = [...],
  citations = ["manual.pdf:3", "faq.md:1"]
)
```

---

## 4. Módulo a módulo

---

### 4.1 `app/core/config.py` — Configuração centralizada

**Por que existe:**
Sem configuração centralizada, valores como `chunk_size=512` ficam espalhados por vários arquivos. Mudar um parâmetro vira uma caça ao tesouro. Com `Settings`, você muda o `.env` e o sistema inteiro se adapta.

**Como funciona:**
```python
# app/core/config.py

class Settings(BaseSettings):
    chunk_size: int = Field(default=512)
    chunk_overlap: int = Field(default=64)
    retrieval_top_k: int = Field(default=5)
    llm_model: str = Field(default="gemini-2.5-flash-lite-preview-06-17")
    # ...

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
```

`BaseSettings` (do `pydantic-settings`) lê automaticamente o arquivo `.env` e converte os valores para os tipos corretos. Se você colocar `CHUNK_SIZE=abc` no `.env`, ele lança erro imediatamente na inicialização — não em alguma query aleatória às 2 da manhã.

**`@lru_cache(maxsize=1)`:** garante que o arquivo `.env` é lido uma única vez durante toda a vida do processo. Sem isso, cada chamada leria o arquivo do disco de novo — desnecessário.

**Como usar em qualquer módulo:**
```python
from app.core.config import get_settings

settings = get_settings()
print(settings.chunk_size)       # 512
print(settings.retrieval_top_k)  # 5
print(settings.llm_model)        # "gemini-2.5-flash-lite-preview-06-17"
```

---

### 4.2 `app/core/models.py` — Contratos de dados

**Por que existe:**
Sem tipos compartilhados, cada módulo inventa seu formato. O loader retorna um dict, o chunker espera uma string, o embedder recebe uma lista. O resultado são bugs silenciosos que só aparecem em produção.

**Os dois tipos do sistema:**
```python
# app/core/models.py

@dataclass
class Document:
    source: Path     # Path("data/docs/manual.pdf")
    content: str     # texto completo extraído do arquivo
    metadata: dict   # {"file_type": "pdf", "page_count": 12}

@dataclass
class Chunk:
    chunk_id: str    # "manual.pdf:3"  ← vira a citação na resposta
    source: Path     # Path("data/docs/manual.pdf")  ← herdado do Document
    content: str     # "...512 caracteres de texto..."
    metadata: dict   # {"file_type": "pdf", "page_count": 12, "chunk_index": 3}
```

**Por que `Chunk` copia `source` do `Document`?**
Depois do chunking, o `Document` original é descartado. Só os `Chunk`s continuam no pipeline. Se o `Chunk` não carregasse `source`, a informação de origem se perderia antes de chegar nas citações.

**Por que `field(default_factory=dict)` em vez de `metadata: dict = {}`?**
```python
# BUG: dict padrão compartilhado entre instâncias
@dataclass
class Document:
    metadata: dict = {}   # ERRADO

d1 = Document(source=Path("a.md"), content="a")
d2 = Document(source=Path("b.md"), content="b")
d1.metadata["key"] = "value"
print(d2.metadata)  # {"key": "value"}  ← bug silencioso!

# CORRETO: cada instância recebe um dict novo
@dataclass
class Document:
    metadata: dict = field(default_factory=dict)
```

---

### 4.3 `app/ingestion/loaders.py` — Carregadores de arquivo

**Por que existe:**
Cada formato de arquivo tem uma forma diferente de extrair texto. Sem loaders dedicados, o código de chunking ou embedding teria que lidar com PDF, Markdown e TXT — misturando responsabilidades.

**Funções e o que retornam:**
```python
# app/ingestion/loaders.py

load_txt(path: Path) -> Document
# Lê .txt e .md diretamente como texto UTF-8.
# errors="replace" evita crash em arquivos com encoding diferente.
# Exemplo:
doc = load_txt(Path("data/docs/guia.md"))
# doc.content = "# Título\n\nConteúdo do arquivo..."
# doc.metadata = {"file_type": "md"}

load_pdf(path: Path) -> Document
# Usa pypdf para extrair texto página por página.
# Páginas sem texto (scans) contribuem string vazia.
# Exemplo:
doc = load_pdf(Path("data/docs/manual.pdf"))
# doc.content = "Texto da pág 1\nTexto da pág 2\n..."
# doc.metadata = {"file_type": "pdf", "page_count": 12}

load_document(path: Path) -> Document
# Dispatcher: olha a extensão e chama o loader correto.
# Lança ValueError explícito para extensões não suportadas.
# Exemplo:
doc = load_document(Path("data/docs/arquivo.pdf"))  # chama load_pdf
doc = load_document(Path("data/docs/notas.csv"))    # lança ValueError

load_directory(directory: Path) -> list[Document]
# Percorre a pasta recursivamente.
# Carrega arquivos suportados, pula os outros com aviso no terminal.
# Exemplo:
docs = load_directory(Path("data/docs"))
# [Document(source=PosixPath('data/docs/guia.md'), ...),
#  Document(source=PosixPath('data/docs/manual.pdf'), ...)]
```

**Por que `load_document` lança erro mas `load_directory` pula silenciosamente?**
`load_document` é chamado com um arquivo específico — quem chamou provavelmente errou. `load_directory` percorre uma pasta que pode ter `.gitignore`, imagens e outros arquivos ao lado dos documentos — pular é o comportamento correto.

**O padrão dispatcher `_LOADER_MAP`:**
```python
_LOADER_MAP = {
    ".md":  load_txt,
    ".txt": load_txt,
    ".pdf": load_pdf,
}
# Adicionar suporte a .docx no futuro:
# from app.ingestion.loaders import load_docx
# _LOADER_MAP[".docx"] = load_docx
# Uma linha. Nenhum if/elif modificado.
```

---

### 4.4 `app/processing/chunker.py` — Divisão em chunks

**Por que chunking existe:**
Um documento inteiro não serve como unidade de busca por dois motivos:
1. **Limite de contexto:** o LLM não consegue processar documentos inteiros no prompt
2. **Precisão da busca:** vetorizar um documento inteiro dilui o significado — o vetor representa "tudo" ao mesmo tempo. Chunks menores produzem vetores mais específicos e buscas mais precisas.

**Por que overlap (sobreposição)?**
```
Texto original: "...O prazo é de 30 dias. | Para solicitar, acesse o portal..."
                                          ^
                               fronteira entre chunks

Sem overlap: "...O prazo é de 30 dias."   |  "Para solicitar, acesse o portal..."
             A frase está dividida. Nenhum chunk tem o contexto completo.

Com overlap de 64 chars:
Chunk 0: "...O prazo é de 30 dias. Para solicitar, aces"
Chunk 1: "O prazo é de 30 dias. Para solicitar, acesse o portal..."
```

O overlap garante que informações na fronteira entre chunks apareçam em pelo menos um chunk completo.

**Funções:**
```python
# app/processing/chunker.py

chunk_document(
    document: Document,
    chunk_size: int | None = None,    # padrão: settings.chunk_size (512)
    chunk_overlap: int | None = None, # padrão: settings.chunk_overlap (64)
) -> list[Chunk]

# Exemplo:
doc = Document(source=Path("guia.md"), content="texto longo " * 200)
chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
# chunks[0].chunk_id = "guia.md:0"
# chunks[1].chunk_id = "guia.md:1"
# chunks[1].content começa com as últimas 20 chars do chunks[0].content

chunk_documents(documents: list[Document]) -> list[Chunk]
# Aplica chunk_document em cada Document e achata tudo numa lista.
# Usado pelo ingest_service: chunk_documents(load_directory(docs_dir))
```

**Como o `RecursiveCharacterTextSplitter` decide onde cortar:**
```
separators = ["\n\n", "\n", " ", ""]

Prioridade:
  1. "\n\n"  → divide em parágrafos (preserva unidades de significado)
  2. "\n"    → divide em linhas (se parágrafo ainda for grande)
  3. " "     → divide em palavras (se linha ainda for grande)
  4. ""      → divide em caracteres (último recurso, raramente atingido)

Resultado: o splitter prefere cortes naturais e raramente parte uma frase no meio.
```

**`length_function=len` mede caracteres, não tokens.** Tokens seriam mais precisos para o LLM, mas exigiriam carregar um tokenizador. Para a maioria dos casos, caracteres são suficientes. Com textos em inglês, 1 token ≈ 4 caracteres; em português, pode variar.

---

### 4.5 `app/embeddings/embedder.py` — Conversão de texto para vetor

**O que é um embedding?**
Um modelo de embedding lê uma frase e devolve um vetor de ~384 números que **captura o significado semântico** da frase. A propriedade fundamental:

> *Frases com significado similar ficam com vetores próximos no espaço vetorial.*

```
"política de reembolso"     → [0.12, -0.45, 0.83, ...]
"regras de devolução"       → [0.11, -0.43, 0.79, ...]  ← parecido!
"receita de bolo de cenoura" → [0.87,  0.23, -0.41, ...]  ← diferente
```

Essa propriedade é o que torna o RAG possível: a pergunta do usuário e os chunks relevantes ficam próximos no espaço vetorial.

**A classe `Embedder`:**
```python
# app/embeddings/embedder.py

class Embedder:
    def __init__(self, provider: str, model: str, api_key: str = "") -> None:
        # provider="local"  → carrega SentenceTransformer (~90MB, roda no CPU)
        # provider="gemini" → cria cliente da API Google

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # Para INGESTÃO: recebe N strings, retorna N vetores
        # Provider local:  usa task_type implícito (sem distinção)
        # Provider gemini: usa task_type="retrieval_document"
        #
        # Exemplo:
        # vectors = embedder.embed_texts(["texto a", "texto b"])
        # len(vectors)     → 2
        # len(vectors[0])  → 384  (para all-MiniLM-L6-v2)

    def embed_query(self, query: str) -> list[float]:
        # Para QUERY: recebe 1 string, retorna 1 vetor
        # Provider gemini: usa task_type="retrieval_query"
        # (vetores de query e document são diferentes para melhor recall)
```

**Por que dois métodos diferentes (`embed_texts` vs `embed_query`)?**
Para o provider Google, existe uma distinção semântica importante:
- `retrieval_document`: otimizado para "ser encontrado" — usado nos chunks
- `retrieval_query`: otimizado para "encontrar" — usado na pergunta

Usar o tipo errado degradaria a qualidade da busca. Para o provider local (`all-MiniLM-L6-v2`), os dois métodos fazem a mesma coisa — a distinção não existe nesse modelo.

**`@lru_cache(maxsize=1)` no `get_embedder()`:**
```python
@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    settings = get_settings()
    return Embedder(provider=settings.embedding_provider, ...)
```

Carregar o `SentenceTransformer` leva 3–5 segundos e ~200MB de RAM. Sem o cache, cada chamada ao pipeline recarregaria o modelo. Com o cache, o modelo é carregado uma vez e reutilizado em todas as queries.

---

### 4.6 `app/vectorstore/chroma_store.py` — Banco vetorial

**O que é Chroma?**
Um banco de dados especializado em vetores. Internamente, usa uma estrutura chamada **HNSW (Hierarchical Navigable Small World)** — um grafo que permite encontrar os N vetores mais próximos de uma query em milissegundos, mesmo com milhões de vetores armazenados.

Sem o Chroma, você teria que comparar o vetor da pergunta com todos os vetores dos chunks um por um — O(N) comparações. Com HNSW, a busca é aproximadamente O(log N).

**A classe `ChromaStore`:**
```python
# app/vectorstore/chroma_store.py

class ChromaStore:
    def __init__(self, persist_dir: Path) -> None:
        # PersistentClient: salva tudo em disco (não perde ao reiniciar o processo)
        # get_or_create_collection: idempotente — retorna existente ou cria nova
        # hnsw:space="cosine": usa similaridade de cosseno (melhor para texto)

    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        # upsert em vez de add: atualiza chunk existente pelo chunk_id
        # Se você re-ingerir um documento, não duplica — apenas atualiza.

    def search(self, query_vector: list[float], top_k: int) -> list[Chunk]:
        # Retorna os top_k chunks mais similares ao query_vector
        # Resultados em ordem decrescente de similaridade (mais similar primeiro)

    def count(self) -> int:
        # Quantos chunks estão indexados atualmente

    def reset(self) -> None:
        # Apaga tudo e começa do zero (para re-ingestão completa)
```

**Por que `cosine` e não `l2` (distância euclidiana)?**
```
Similaridade de cosseno mede o ÂNGULO entre vetores, ignorando magnitude.
Distância L2 mede a DISTÂNCIA absoluta.

Para texto:
  "reembolso"         → vetor de magnitude 1.0
  "política de reembolso de produtos"  → vetor de magnitude maior (frase mais longa)

Com L2:  a frase longa fica "longe" mesmo tendo o mesmo significado.
Com cos: o ângulo entre os dois é pequeno → alta similaridade. Correto.
```

**O problema dos tipos no Chroma:**
O Chroma só aceita `str`, `int`, `float`, `bool` nos metadados. Por isso existem duas funções auxiliares:

```python
def _to_chroma_metadata(chunk: Chunk) -> dict:
    # Converte Path para str, filtra tipos incompatíveis (None, list, dict aninhado)
    flat = {"source": str(chunk.source)}
    for key, value in chunk.metadata.items():
        if isinstance(value, (str, int, float, bool)):
            flat[key] = value
    return flat

def _from_chroma_metadata(chunk_id: str, content: str, metadata: dict) -> Chunk:
    # Reconstrói Chunk a partir do metadata plano retornado pelo Chroma
    source = Path(metadata.get("source", ""))
    chunk_meta = {k: v for k, v in metadata.items() if k != "source"}
    return Chunk(chunk_id=chunk_id, source=source, content=content, metadata=chunk_meta)
```

---

### 4.7 `app/retrieval/retriever.py` — Ponte entre pergunta e chunks

**Por que existe como módulo separado?**
O retriever poderia ter seu código diretamente no `query_service`. Mas isolá-lo tem valor: você pode testar a busca sem o gerador, trocar a estratégia de busca (ex: hybrid search com BM25) sem tocar no gerador, e o código fica mais legível.

```python
# app/retrieval/retriever.py

def retrieve(question: str, top_k: int | None = None) -> list[Chunk]:
    settings = get_settings()
    k = top_k if top_k is not None else settings.retrieval_top_k

    query_vector = get_embedder().embed_query(question)
    return get_chroma_store().search(query_vector, top_k=k)
```

É propositalmente pequeno. O retriever não tem lógica própria — ele orquestra o embedder e o store. Se você quisesse adicionar **re-ranking** (reordenar os chunks recuperados usando um modelo mais preciso), faria isso aqui:

```python
# Versão futura com re-ranking:
def retrieve(question: str, top_k: int | None = None) -> list[Chunk]:
    k = top_k or get_settings().retrieval_top_k
    query_vector = get_embedder().embed_query(question)
    candidates = get_chroma_store().search(query_vector, top_k=k * 3)  # busca mais
    return rerank(question, candidates)[:k]  # re-ordena e corta
```

---

### 4.8 `app/generation/generator.py` — Geração de resposta

**O que é grounding?**
Grounding é a técnica de restringir o LLM a responder apenas com base no contexto fornecido, não com base no seu treinamento. Sem grounding, o modelo pode inventar informações plausíveis mas falsas (**alucinação**).

A instrução de grounding está no prompt:
```python
def _build_prompt(question: str, context: str) -> str:
    return f"""You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
- Answer solely based on the context below.
- If the answer is not present in the context, say exactly: "I could not find..."
- Do not use any knowledge outside the provided context.
...

Context:
{context}

Question: {question}

Answer:"""
```

**Por que o prompt é em inglês se os documentos podem ser em português?**
LLMs modernos entendem instruções em qualquer idioma. O prompt em inglês serve para garantir melhor consistência nas instruções — o modelo responderá no idioma da **pergunta**, não do prompt de sistema.

**A função `_build_context`:**
```python
def _build_context(chunks: list[Chunk]) -> str:
    parts = []
    for chunk in chunks:
        parts.append(f"[Source: {chunk.chunk_id}]\n{chunk.content}")
    return "\n\n---\n\n".join(parts)

# Resultado:
# [Source: manual.pdf:3]
# Reembolsos são aceitos em até 30 dias...
#
# ---
#
# [Source: faq.md:1]
# Para solicitar reembolso, acesse o portal...
```

O label `[Source: ...]` permite que o LLM mencione as fontes na resposta, produzindo citações naturais.

**Fallback sem chunks:**
```python
def generate_answer(question: str, chunks: list[Chunk]) -> GenerationResult:
    if not chunks:
        return GenerationResult(answer=_NO_CONTEXT_ANSWER, chunks=[])
    # ...
```

Se o retriever não encontrar nada relevante (coleção vazia, pergunta muito distante dos documentos), o gerador responde imediatamente sem chamar a API. Economiza tokens e evita que o LLM invente uma resposta sem base.

**O dataclass `GenerationResult`:**
```python
@dataclass
class GenerationResult:
    answer: str
    chunks: list[Chunk]

    @property
    def citations(self) -> list[str]:
        return [c.chunk_id for c in self.chunks]
        # ["manual.pdf:3", "faq.md:1"]
```

---

### 4.9 `app/services/` — Orquestração dos pipelines

Os serviços são a camada que amarra tudo junto. Tanto a CLI quanto a API chamam os mesmos serviços — sem duplicação de lógica.

**`ingest_service.py`:**
```python
def ingest(docs_dir: Path | None = None, reset: bool = False) -> IngestResult:
    # 1. Obtém o store (singleton)
    # 2. Se reset=True, apaga tudo
    # 3. load_directory → chunk_documents → embed_texts → add_chunks
    # 4. Retorna estatísticas

# IngestResult:
# - n_documents: int    (quantos arquivos foram carregados)
# - n_chunks: int       (quantos chunks foram indexados)
# - elapsed_seconds: float
# - docs_dir: Path

# Exemplo:
result = ingest(docs_dir=Path("data/docs"), reset=False)
print(f"Indexados {result.n_chunks} chunks de {result.n_documents} documentos")
```

**`query_service.py`:**
```python
def query(question: str, top_k: int | None = None) -> QueryResult:
    # 1. retrieve(question) → chunks
    # 2. generate_answer(question, chunks) → GenerationResult
    # 3. Retorna QueryResult

# QueryResult:
# - question: str
# - answer: str
# - chunks: list[Chunk]
# - citations: list[str]  ← property calculada

# Exemplo:
result = query("Qual é a política de reembolso?")
print(result.answer)
print(result.citations)  # ["manual.pdf:3", "faq.md:1"]
```

**Por que ter essa camada se os serviços são pequenos?**
Sem ela, a CLI precisaria importar diretamente `retrieve`, `generate_answer`, `load_directory`, etc. Se a lógica mudasse (ex: adicionar logging, cache de queries, validação de input), você precisaria mudar em dois lugares (CLI e API). Com os serviços, muda em um lugar só.

---

### 4.10 `app/cli/main.py` — Interface de linha de comando

Usa **Typer** (CLI) e **Rich** (output colorido no terminal).

**Dois comandos:**

```bash
# Ingestão
python -m app.cli.main ingest
python -m app.cli.main ingest --docs-dir /outro/diretorio
python -m app.cli.main ingest --reset   # apaga tudo antes de reingerir

# Query
python -m app.cli.main ask "Qual é a política de reembolso?"
python -m app.cli.main ask "..." --top-k 3
python -m app.cli.main ask "..." --show-chunks   # mostra chunks usados
```

**Exemplo de output do `ask`:**

```
Question: Qual é a política de reembolso?

╭──────────── Answer ────────────╮
│                                │
│  Segundo os documentos,        │
│  reembolsos são aceitos em     │
│  até 30 dias após a compra...  │
│                                │
╰────────────────────────────────╯

Sources:
  • manual.pdf:3
  • faq.md:1
```

**Por que importar os serviços dentro da função, não no topo do arquivo?**
```python
@app.command()
def ingest(...):
    from app.services.ingest_service import ingest as run_ingest  # import local
    ...
```

Imports locais (dentro da função) tornam a CLI mais rápida para responder a `--help`, porque o Python não carrega o modelo de embedding nem conecta ao Chroma até que o comando seja de fato executado.

---

### 4.11 `app/api/` — Interface HTTP (FastAPI)

**Dois endpoints:**

```
POST /api/ingest
  Body:  {"reset": false, "docs_dir": null}
  Resp:  {"n_documents": 3, "n_chunks": 47, "elapsed_seconds": 12.3, "docs_dir": "..."}

POST /api/ask
  Body:  {"question": "Qual é a política de reembolso?", "top_k": 5}
  Resp:  {
           "question": "...",
           "answer": "...",
           "citations": ["manual.pdf:3", "faq.md:1"],
           "chunks": [{"chunk_id": "...", "source": "...", "content": "..."}]
         }

GET /health
  Resp:  {"status": "ok"}
```

**Como rodar:**
```bash
uvicorn app.api.main:app --reload --port 8000
# Acesse http://localhost:8000/docs para a interface Swagger interativa
```

**`router.py` vs `main.py` — por que dois arquivos?**
`main.py` cria o app FastAPI e registra os routers. `router.py` define as rotas. Essa separação permite adicionar múltiplos routers no futuro (ex: `/api/v2/`) sem precisar editar o arquivo principal da aplicação.

**Modelos Pydantic para request/response:**
```python
class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = None

class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[str]
    chunks: list[ChunkResponse]
```

FastAPI usa esses modelos para validar inputs automaticamente e gerar documentação Swagger. Se você enviar `top_k: "abc"`, FastAPI retorna 422 antes mesmo de chegar ao seu código.

---

### 4.12 `app/eval/evaluator.py` — Avaliação do pipeline

**Por que avaliar?**
RAG tem muitos parâmetros para ajustar: `chunk_size`, `chunk_overlap`, `top_k`, modelo de embedding. Sem métricas, você ajusta no escuro. Com métricas, você pode comparar "chunk_size=256 vs chunk_size=512" e ver qual produz respostas melhores.

**Duas métricas implementadas:**

```
Keyword Score:
  Pergunta: "Qual é a política de reembolso?"
  Palavras esperadas: ["30 dias", "reembolso", "prazo"]
  Resposta gerada: "...reembolsos em até 30 dias..."
  Score: 2/3 = 0.67

Retrieval Score:
  Pergunta: "..."
  Chunks esperados: ["manual.pdf:3", "faq.md:1"]
  Chunks recuperados: ["manual.pdf:3", "guia.md:0", "faq.md:1", ...]
  Score: 2/2 = 1.0 (ambos os esperados apareceram no top-k)
```

**O dataclass `EvalCase`:**
```python
@dataclass
class EvalCase:
    question: str
    expected_keywords: list[str] = field(default_factory=list)
    relevant_chunk_ids: list[str] = field(default_factory=list)
```

**Como usar:**
```python
from app.eval.evaluator import EvalCase, evaluate, print_report

cases = [
    EvalCase(
        question="Qual é o prazo de reembolso?",
        expected_keywords=["30 dias", "prazo", "reembolso"],
        relevant_chunk_ids=["manual.pdf:3"],
    ),
]
results = evaluate(cases, top_k=5)
print_report(results)
```

**Output do `print_report`:**
```
============================================================
  EVALUATION REPORT  (2 questions)
============================================================
  Avg keyword score:   83.3%
  Avg retrieval score: 100.0%
============================================================

[1] ✓ Qual é o prazo de reembolso?
    Keyword score:   100.0% (3/3)
    Retrieval score: 100.0% (1/1)
    Retrieved:       manual.pdf:3, faq.md:1, guia.md:0
    Answer snippet:  Segundo os documentos, o prazo para solicitar reembolso é de 30 dias...
```

**Limitações dessas métricas:**
- Keyword score é frágil: a resposta pode ser correta sem usar as palavras exatas
- Retrieval score requer que você saiba quais chunks são relevantes (trabalhoso de anotar)
- Para projetos sérios, use LLM-as-judge (um segundo LLM avalia a resposta) ou RAGAs

---

## 5. Padrão singleton com `@lru_cache`

Três módulos usam esse padrão: `get_settings()`, `get_embedder()`, `get_chroma_store()`.

```python
@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder(...)
```

**Por quê:** cada um desses objetos é caro para criar (lê disco, carrega modelo, abre conexão). `lru_cache` garante que a criação acontece exatamente uma vez por processo.

**Nos testes:** para isolar testes, limpe o cache antes do teste:
```python
def test_algo():
    get_embedder.cache_clear()
    # agora get_embedder() cria uma nova instância
```

---

## 6. Como rodar o projeto do zero

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Configurar o ambiente
cp .env.example .env
# Edite .env e adicione sua GEMINI_API_KEY

# 3. Adicionar documentos
# Coloque seus .md, .txt ou .pdf em data/docs/

# 4. Ingerir documentos
python -m app.cli.main ingest

# 5. Fazer perguntas
python -m app.cli.main ask "Qual é a política de reembolso?"
python -m app.cli.main ask "Quais são os planos disponíveis?" --show-chunks

# 6. Iniciar a API (opcional)
uvicorn app.api.main:app --reload --port 8000

# 7. Rodar avaliação (opcional)
python scripts/run_eval.py --cases data/eval_cases.json

# 8. Rodar testes
python -m pytest tests/ -v
```

---

## 7. Parâmetros importantes para ajuste

| Parâmetro | Default | Efeito de aumentar | Efeito de diminuir |
|---|---|---|---|
| `CHUNK_SIZE` | 512 | Chunks maiores, mais contexto por chunk, busca menos precisa | Chunks menores, busca mais precisa, pode perder contexto |
| `CHUNK_OVERLAP` | 64 | Menos risco de perder info nas fronteiras, mais dados redundantes | Mais risco de informação fragmentada |
| `RETRIEVAL_TOP_K` | 5 | Mais contexto para o LLM, prompt maior, mais custo | Menos contexto, risco de não incluir a informação necessária |
| `LLM_MODEL` | flash-lite | — | — |
| `LLM_MODEL_STRONG` | flash | Mais qualidade, mais lento/caro | — |

---

## 8. Falhas comuns de RAG e como diagnosticar

### "A resposta está errada mas o documento tem a informação"

Provável causa: **falha de retrieval**. O chunk certo não foi recuperado.

Diagnóstico:
```bash
python -m app.cli.main ask "sua pergunta" --show-chunks
```
Se o chunk correto não aparecer na lista de chunks recuperados, o problema é na busca — não na geração.

Soluções:
- Diminuir `CHUNK_SIZE` (chunks mais específicos = busca mais precisa)
- Aumentar `RETRIEVAL_TOP_K` (recuperar mais candidatos)
- Reformular a pergunta para usar as mesmas palavras do documento

### "O LLM responde coisas que não estão no documento"

Causa: **alucinação** — o LLM está usando conhecimento do treinamento, não do contexto.

Diagnóstico: verifique se o prompt de grounding está chegando corretamente:
```python
from app.generation.generator import _build_prompt, _build_context
from app.retrieval.retriever import retrieve

chunks = retrieve("sua pergunta")
context = _build_context(chunks)
prompt = _build_prompt("sua pergunta", context)
print(prompt)  # inspecione o prompt completo
```

### "A API retorna 500 na primeira chamada depois de uma longa pausa"

Causa: o `PersistentClient` do Chroma pode ter fechado a conexão. O singleton `get_chroma_store()` ainda existe mas o cliente interno expirou.

Solução imediata: reiniciar o processo. Solução estrutural: adicionar retry com `get_chroma_store.cache_clear()` no handler de erro da API.

### "A ingestão está lenta"

Causas possíveis:
1. Muitos documentos pequenos (overhead de I/O por arquivo)
2. `CHUNK_SIZE` muito pequeno (muitos chunks para embedar)
3. Provider de embedding `"gemini"` com muitas chamadas de API

Diagnóstico: verifique `result.elapsed_seconds` do `IngestResult` e `result.n_chunks`. Se `n_chunks` for muito alto (>10.000), considere aumentar o `CHUNK_SIZE`.

---

## 9. O que expandir depois

| Funcionalidade | Onde adicionar | Complexidade |
|---|---|---|
| Re-ranking dos chunks recuperados | `app/retrieval/retriever.py` | Média |
| Hybrid search (vetorial + BM25) | `app/vectorstore/chroma_store.py` | Alta |
| Cache de respostas para queries repetidas | `app/services/query_service.py` | Baixa |
| Suporte a `.docx` | `app/ingestion/loaders.py` | Baixa |
| LLM-as-judge para avaliação | `app/eval/evaluator.py` | Média |
| Autenticação na API | `app/api/` | Média |
| Streaming de respostas na API | `app/api/router.py` + gerador | Média |
| Interface web (chat UI) | novo módulo | Alta |
