# SupportAI — Intelligent E-Commerce Customer Support Assistant

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white) ![RAG](https://img.shields.io/badge/AI-RAG%20%2B%20LLM-blue)

An end-to-end AI-powered customer support application combining **Machine Learning, Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs)** to deliver source-grounded e-commerce assistance with explicit knowledge and access limitations.

Developed as a Data Science & AI capstone project.

## Project at a glance

| Metric | Result |
|---|---:|
| Intent classes | 46 |
| Unique customer requests after preprocessing | 44,605 |
| Knowledge base documents (before chunking) | 30,115 |
| Held-out Bitext test accuracy | 99.33% |
| Held-out Bitext Macro F1 | 99.33% |
| Synthetic generalization accuracy | 93.42% (71/76) |
| End-to-end expected-answer success | 81.25% (13/16) |
| Fallback correctness in evaluation | 100% |
| Mean successful response time in evaluation | 3.47 s |

These are experimental results, not production service guarantees. Classification accuracy and answer-generation success measure different components.

## Table of contents

- [Overview and business problem](#overview-and-business-problem)
- [Key features](#key-features)
- [System architecture](#system-architecture)
- [Datasets and knowledge base](#datasets-and-knowledge-base)
- [Data preparation and leakage checks](#data-preparation-and-leakage-checks)
- [Machine learning](#machine-learning)
- [Intent routing](#intent-routing)
- [Retrieval-augmented generation](#retrieval-augmented-generation)
- [LLM integration](#llm-integration)
- [End-to-end evaluation](#end-to-end-evaluation)
- [Application and persistence](#application-and-persistence)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Installation and usage](#installation-and-usage)
- [Example queries](#example-queries)
- [Limitations and future work](#limitations-and-future-work)
- [Author and acknowledgments](#author-and-acknowledgments)

## Overview and business problem

E-commerce support teams receive repetitive questions about orders, returns, refunds, payments, accounts, and products. Traditional rule-based chatbots can struggle with paraphrased requests, while standalone generative models may produce plausible but unsupported answers or imply access to private customer information.

SupportAI addresses these challenges through a modular architecture that separates intent understanding, routing, information retrieval, and answer generation. Rather than sending every question directly to an LLM, the application first determines what the customer wants and whether the available knowledge can support a response.

### Objectives

- Recognize customer intent across different natural-language expressions.
- Retrieve relevant evidence from a domain-specific knowledge base.
- Generate contextual answers with traceable sources.
- Communicate limitations for account-specific or dynamic requests.
- Return a fallback when sufficient evidence is unavailable.
- Provide a usable chat interface with persistent conversation history and technical observability.

The potential business value is reduced repetitive support workload and more consistent self-service guidance. Actual cost savings, customer satisfaction, and ticket deflection have not been measured.

## Key features

- 46-class NLP intent classification using sentence embeddings and a targeted weighted Linear SVM.
- Three-way intent routing: RAG, RAG + Limitation, and Fallback.
- Hybrid retrieval combining semantic similarity and TF-IDF keyword search through Reciprocal Rank Fusion (RRF).
- Source-based metadata filtering and product relevance checks.
- Context-grounded answer generation using GPT-OSS 120B via Groq.
- Source display, fallback handling, and explicit access limitations.
- Streamlit chat interface, SQLite conversation persistence, and Developer Mode.
- Modular Python implementation with separate experimentation and application layers.

## System architecture

```mermaid
flowchart TD
    A[Customer query / Streamlit] --> B[Sentence Transformer embedding]
    B --> C[Targeted Weighted Linear SVM]
    C --> D{Intent Router}
    D -->|RAG| E[Metadata filtering]
    D -->|RAG + Limitation| E
    D -->|Fallback| J[Fallback response]
    K[(Knowledge base)] --> E
    E --> F[Semantic search]
    E --> G[TF-IDF keyword search]
    F --> H[RRF fusion and relevance checks]
    G --> H
    H -->|Sufficient evidence| I[Top 3 chunks / GPT-OSS 120B]
    H -->|Insufficient evidence| J
    I --> L[Answer and sources / limitation when required]
    L --> M[Streamlit response]
    J --> M
    M --> N[(SQLite chat history)]
```

The classifier predicts intent, the router determines the response strategy, retrieval identifies evidence, and the LLM formulates the answer. The diagram is a conceptual view of the pipeline rather than a complete call graph.

## Datasets and knowledge base

| Source | Purpose | Content |
|---|---|---|
| Bitext Retail E-Commerce | Supervised intent classification | Labeled customer requests |
| Ecom Chatbot Finetuning dataset | RAG | Product and e-commerce information |
| Amazon Help Center | RAG | 15 public support articles |

The consolidated knowledge base contains approximately 30,100 Ecom documents and 15 Amazon Help Center documents, totaling 30,115 records before chunking.

Amazon support articles cover topics such as returns, refunds, order information, payments, and support options. Public help content was collected using web scraping and cleaned before integration. Source identifiers and metadata are retained to support retrieval and traceability.

The datasets serve different purposes: Bitext teaches the classifier to recognize intent, whereas the RAG sources supply evidence for answering questions. An intent-to-knowledge mapping was used to assess compatibility rather than assuming every intent was answerable.

## Data preparation and leakage checks

Exploratory data analysis included schema inspection, missing-value and duplicate checks, intent distributions, source coverage, document compatibility, and review of representative samples.

- Normalization and duplicate removal eliminated 279 repeated requests, leaving 44,605 unique examples.
- Stratified 80/20 split: 35,684 training and 8,921 held-out test examples.
- Intent and category labels were retained for classification and routing.
- RAG documents were standardized and consolidated with source metadata.
- An exact-text overlap check between Bitext and RAG documents found zero matches. This does not rule out semantic overlap or every possible form of leakage.
- Data augmentation was used to improve training coverage of difficult expressions; the held-out test set was kept separate from model development.

Processed data uses CSV and Parquet formats. Notebooks document the exploratory and experimental workflow.

## Machine learning

### Text representation

The `sentence-transformers/all-MiniLM-L6-v2` model converts natural-language requests into dense sentence embeddings. This representation captures semantic similarity beyond exact word matches. Traditional stemming or lemmatization was not used as a required step in the embedding pipeline.

### Model selection

Initial experiments compared Naive Bayes, Logistic Regression, and Linear SVM. Linear SVM was selected and improved through augmentation and class weighting.

**Final classifier: Targeted Weighted Linear SVM.**

Targeted augmentation introduces alternative expressions for challenging intents, while class weighting helps address uneven classification performance. This is particularly important when customers use different wording to express the same underlying request.

### Development set results (92 examples)

| Experiment | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline | 65.22% | 59.96% |
| Augmented | 76.09% | 74.44% |
| Weighted | 85.87% | 84.86% |
| **Targeted + Weighted** | **86.96%** | **85.72%** |

Development accuracy improved by **21.74 percentage points** over the baseline.

### Final evaluation

| Evaluation set | Size | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Held-out Bitext test | 8,921 | 99.33% | 99.33% |
| Synthetic generalization test 1 | 36 | 97.22% (35/36) | — |
| Synthetic generalization test 2 | 40 | 90.00% (36/40) | — |
| Combined synthetic tests | 76 | 93.42% (71/76) | — |

Macro F1 gives equal importance to each class. The synthetic tests assess robustness to alternative phrasing but are small and do not represent real customer traffic. The difference between in-domain and generalization results highlights the importance of evaluation beyond a conventional test split.

## Intent routing

| Route | Intent count | Behavior |
|---|---:|---|
| RAG | 5 | Retrieve evidence and generate a supported answer |
| RAG + Limitation | 21 | Provide general guidance and disclose unavailable account-specific or live information |
| Fallback | 20 | Avoid unsupported answers when knowledge coverage is insufficient |

Routing uses the predicted intent and its knowledge mapping. It is a rule-based decision layer, not a second trained ML classifier. The routing policy also distinguishes support knowledge from product-related information.

For example, a return policy question can use documented policy information, while an invoice request can receive instructions without claiming that the assistant can access the customer's invoice.

## Retrieval-augmented generation

RAG supplies relevant external knowledge to the language model instead of relying only on its pretrained knowledge.

1. **Metadata filtering:** Restrict candidate documents based on the intent and relevant knowledge source.
2. **Semantic retrieval:** Compare query and document embeddings to identify semantically related content.
3. **Keyword retrieval:** Use TF-IDF to capture exact terms, product identifiers, and lexical relevance.
4. **Reciprocal Rank Fusion:** Combine rankings from semantic and keyword retrieval. RRF rewards documents ranked highly by either method without directly mixing incompatible raw score scales.
5. **Relevance checks:** Assess whether retrieved evidence is suitable; avoid unsupported product matches.
6. **Context selection:** Pass the top three relevant chunks to the LLM when retrieval succeeds.

The hybrid approach is designed to balance semantic understanding and precise lexical matching. Metadata filtering reduces cross-source mismatches, and product verification helps prevent responses about the wrong item.

A dedicated external vector database is not required for this prototype. Semantic similarity is computed over document embeddings. This keeps the system lightweight, but larger deployments may benefit from indexed vector search.

## LLM integration

| Component | Implementation |
|---|---|
| Model | GPT-OSS 120B (`openai/gpt-oss-120b`) |
| Provider | Groq |
| Context | Retrieved knowledge chunks |
| Response policy | Evidence-grounded answers, sources, limitations, and fallback |

The LLM receives the user query and retrieved context, and is instructed to answer within the available evidence. Source identifiers support traceability; invalid source references can be checked by the pipeline. Grounding reduces hallucination risk but does not guarantee factual correctness.

The application uses a hosted LLM API for generation. Retrieval and classification operate on local project artifacts; it does not connect to live retailer order, inventory, or payment systems.

## End-to-end evaluation

The integrated pipeline was evaluated on 30 scenarios covering answerable requests and fallback behavior.

| Metric | Result |
|---|---:|
| Successful response among expected-answer scenarios | 13/16 (81.25%) |
| Expected source match among expected-answer scenarios | 11/16 (68.75%) |
| Expected source match among successful responses | 11/13 (84.62%) |
| Fallback correctness | 100% |
| Mean latency for successful responses | 3.47 seconds |

Successful response means the pipeline returned a success status; it is not equivalent to independently verified answer correctness. Source matching measures whether the expected source was retrieved or returned in the evaluated scenario. Latency depends on hardware, network, and provider conditions.

The results demonstrate functional integration while identifying retrieval quality and source matching as priorities for improvement.

## Application and persistence

### Streamlit interface

The application provides a customer-facing chat experience with a sidebar, new-chat functionality, previous conversation selection, knowledge base information, and source display.

Developer Mode exposes technical information for debugging and demonstration, including predicted intent, category, routing, knowledge type, retrieval score, document count, limitation status, fallback reason, model, token usage, and response time where available.

<!-- Add actual application screenshots here after uploading them to the repository. -->

### SQLite

SQLite stores conversation and message history locally, enabling users to start new chats and reopen previous conversations. Streamlit session state manages the active interaction. Persistent history should not be confused with guaranteed multi-turn LLM memory or production-grade user isolation.

## Technology stack

| Layer | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy, CSV, Parquet |
| Experimentation | Jupyter Notebook |
| Machine learning | Scikit-learn, Linear SVM, Joblib |
| NLP and embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Retrieval | Semantic similarity, TF-IDF, RRF, metadata filtering |
| Generation | GPT-OSS 120B, Groq |
| Web scraping | Beautiful Soup |
| Frontend | Streamlit |
| Persistence | SQLite |
| Development and version control | VS Code, Git, GitHub |

## Project structure

The following is a logical overview of the main project components; auxiliary files and notebook names may vary in the repository.

```text
support-ai/
├── data/
│   ├── raw/                 # Original datasets
│   └── processed/           # Cleaned datasets and knowledge base
├── notebooks/               # EDA, preprocessing, ML and RAG experiments
├── models/                  # Saved classifier and embedding artifacts
├── src/
│   ├── ml/
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── evaluate.py
│   ├── rag/                 # Retrieval and RAG pipeline
│   ├── intent_router.py
│   └── pipeline.py
├── streamlit_app.py         # Chat interface
└── README.md
```

The persistence layer supports SQLite initialization and conversation/message operations. Model and knowledge artifacts must be available at the paths expected by the application.

## Installation and usage

### Prerequisites

- Python (use the version compatible with the repository dependencies).
- Git and a terminal.
- Groq API key for hosted LLM inference.
- Required datasets, trained model artifacts, and retrieval artifacts.

Clone this repository using its GitHub clone URL, then open the project root in a terminal.

Create a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies if the repository includes a requirements file:

```bash
pip install -r requirements.txt
```

If a dependency manifest is not provided, install the libraries used by the project and record compatible versions before attempting reproduction.

Configure the Groq API key as an environment variable. For example, in PowerShell:

```powershell
$env:GROQ_API_KEY = "your_groq_api_key"
```

On Linux/macOS:

```bash
export GROQ_API_KEY="your_groq_api_key"
```

Never commit actual API keys, `.env` secrets, or private conversation databases. Confirm that the application's configuration reads the environment variable and that the model and knowledge artifacts are present before launching.

Run the application from the project root:

```bash
streamlit run streamlit_app.py
```

The default local Streamlit address is `http://localhost:8501`.

Optional module-level checks:

```bash
python -m src.intent_router
python -m src.rag.rag_pipeline
python -m src.pipeline
```

These commands correspond to the development workflow; exact reproduction depends on the final repository contents and available artifacts. Groq access requires an internet connection and is subject to provider limits.

## Example queries

| Customer query | Expected behavior |
|---|---|
| What is your return policy? | Retrieve policy evidence and provide a sourced answer |
| How can I get a copy of my invoice? | Explain invoice access steps and disclose lack of account access |
| Where is my package right now? | Provide supported tracking guidance without inventing live status |
| Can you check my current refund status? | Explain supported steps and disclose lack of transaction access, or fall back if evidence is insufficient |
| Can you change my delivery address for me? | Avoid claiming to execute account changes |
| Is this specific product currently in stock? | Avoid inventing live stock information |

These are demonstration scenarios and expected behaviors, not additional measured test results.

### Paraphrase robustness demo

The following queries express the same underlying intent and can be used to demonstrate semantic intent recognition:

- How can I get a copy of my invoice?
- Where can I download the invoice for my purchase?
- I need a receipt for my recent order.
- Could you tell me how to access my billing document?

Inspect Developer Mode to compare predicted intents, routing, retrieval evidence, and limitation behavior across these expressions.

## Limitations and future work

- **Static knowledge:** Retailer policies and product information may become outdated; no live inventory or order API is connected.
- **Knowledge coverage:** Not all 46 intents are directly answerable from the current sources.
- **Retrieval accuracy:** Improve expected-source matching, product entity resolution, reranking, and chunking.
- **Out-of-scope detection:** A closed-set classifier may assign an in-domain intent to unrelated requests. Add explicit rejection or calibrated confidence mechanisms.
- **Evaluation:** Expand real-world and adversarial test sets, and measure groundedness, factual correctness, citation accuracy, and customer satisfaction.
- **Conversation context:** Extend multi-turn context handling and distinguish persistence from conversational reasoning.
- **Deployment:** Add automated tests, reproducible dependency management, monitoring, authentication, and privacy controls before production use.
- **Scalability:** Consider vector indexing, caching, and service/API separation as workload increases.

## Author and acknowledgments

**Aysima Adatepe** — Computer Engineering graduate | Data Science & AI

Developed as a Workintech Data Science & AI capstone project, demonstrating end-to-end data preparation, supervised learning, NLP, retrieval engineering, generative AI integration, and application development.

Data and model acknowledgments: Bitext Retail E-Commerce, Ecom Chatbot Finetuning dataset, [Amazon Help Center](https://www.amazon.com/gp/help/customer/display.html), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), and [Groq](https://groq.com/).

This is an educational prototype and is not affiliated with Amazon or any retailer represented in the datasets. Third-party data and model licenses and terms remain applicable. Review redistribution permissions before publishing raw datasets, scraped content, or model artifacts. No project license is asserted here unless a corresponding LICENSE file is provided in the repository.
